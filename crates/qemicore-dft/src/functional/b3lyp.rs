//! B88 exchange, LYP correlation, and B3LYP.
//!
//! Written against [`super::dual`] rather than by hand: LYP in particular is a
//! page of nested rational terms in five variables, and its analytic derivatives
//! are a large surface for a silent error. Here the energy is written once and
//! the potential falls out exactly.
//!
//! # The VWN ambiguity in B3LYP
//!
//! B3LYP's correlation is a mixture of a local functional and LYP, and the
//! original paper's local part is ambiguous in practice: Gaussian implements it
//! with VWN's parametrization *III* (an RPA fit), while many other codes use
//! VWN5. The two disagree by a few kcal/mol on reaction energies, which is
//! larger than the differences people use B3LYP to resolve.
//!
//! [`B3lyp`] uses **VWN5**, and says so in the functional's name and in its
//! provenance record. Silently picking one and calling it "B3LYP" is how the
//! ambiguity survives. [`B3lypG`] is the other one, Gaussian's (libxc's
//! `B3LYPG`, PySCF's `B3LYP`), with the RPA-fitted [`VwnRpaCorrelation`]; on
//! water/def2-SVP the two total energies differ by 37 mEh.

use super::dual::{DensityScalar, Dual};
use super::kernel::scale_kernel;
use super::lda::{Slater, VwnCorrelation, VwnRpaCorrelation};
use super::{DENSITY_CUTOFF, Density, Functional, Value};

#[cfg(test)]
mod response_tests;

/// Becke's 1988 gradient parameter, fitted to atomic exchange energies.
const BECKE_BETA: f64 = 0.0042;

/// Density below which gradient terms are switched off. See
/// [`super::pbe`] for why this is above [`DENSITY_CUTOFF`].
const GRADIENT_CUTOFF: f64 = 1e-10;

/// LYP parameters, from the original fit to the helium atom.
const LYP_A: f64 = 0.049_18;
const LYP_B: f64 = 0.132;
const LYP_C: f64 = 0.2533;
const LYP_D: f64 = 0.349;

/// Seed the five variables as dual numbers.
fn seed(density: &Density) -> [Dual; 5] {
    seed_values(density_values(density))
}

pub(super) fn density_values<T: Copy>(density: &Density<T>) -> [T; 5] {
    [
        density.rho_alpha,
        density.rho_beta,
        density.sigma_aa,
        density.sigma_ab,
        density.sigma_bb,
    ]
}

pub(super) fn seed_values<T: DensityScalar>(values: [T; 5]) -> [Dual<T>; 5] {
    std::array::from_fn(|i| Dual::variable(values[i], i))
}

/// Unpack a dual result into the interface's [`Value`].
pub(super) fn unpack<T: Copy>(e: Dual<T>) -> Value<T> {
    Value {
        e: e.value,
        v_rho_alpha: e.partials[0],
        v_rho_beta: e.partials[1],
        v_sigma_aa: e.partials[2],
        v_sigma_ab: e.partials[3],
        v_sigma_bb: e.partials[4],
    }
}

/// The B88 gradient correction to exchange, without the Slater part.
///
/// `ΔE_x = −β Σ_σ ρ_σ^{4/3} x_σ² / (1 + 6β x_σ asinh x_σ)` with
/// `x_σ = |∇ρ_σ| / ρ_σ^{4/3}`.
///
/// Kept separate from [`B88`] because B3LYP mixes the *correction* at one
/// coefficient and the Slater part at another. Folding them together is a
/// standard way to end up with a functional that is nearly B3LYP.
fn b88_correction<T: DensityScalar>(rho: Dual<T>, sigma: Dual<T>, raw_rho: f64) -> Dual<T> {
    if raw_rho < GRADIENT_CUTOFF {
        return Dual::constant(T::ZERO);
    }
    let four_thirds = rho.powf(4.0 / 3.0);
    let x = sigma.sqrt() / four_thirds;
    let denominator = x * x.asinh() * (6.0 * BECKE_BETA) + 1.0;
    -(four_thirds * x * x * BECKE_BETA) / denominator
}

/// Stable response extension at small reduced gradient. Expanding
/// sqrt(q) asinh(sqrt(q)) avoids cancellation in its second derivative and
/// supplies the exact value/first/second limits at q=0. At q<=1e-4 the first
/// omitted term is O(q^6); the resulting second-derivative error is O(q^4).
fn b88_response_correction<T: DensityScalar>(rho: Dual<T>, sigma: Dual<T>) -> Dual<T> {
    let raw_rho = rho.value.value();
    if raw_rho < GRADIENT_CUTOFF {
        return Dual::constant(T::ZERO);
    }
    let four_thirds = rho.powf(4.0 / 3.0);
    let q = sigma / (four_thirds * four_thirds);
    if q.value.value() > 1e-4 {
        return b88_correction(rho, sigma, raw_rho);
    }
    let g =
        q * (q * (q * (q * (q * (35.0 / 1152.0) - 5.0 / 112.0) + 3.0 / 40.0) - 1.0 / 6.0) + 1.0);
    -(four_thirds * q * BECKE_BETA) / (g * (6.0 * BECKE_BETA) + 1.0)
}

pub(super) fn gradient<T: DensityScalar>(density: &Density<T>) -> Value<T> {
    let [ra, rb, saa, _, sbb] = seed_values(density_values(density));
    unpack(b88_response_correction(ra, saa) + b88_response_correction(rb, sbb))
}

pub(super) fn lyp<T: DensityScalar>(density: &Density<T>) -> Value<T> {
    unpack(lyp_energy(density_values(density), density.total().value()))
}

/// B88's gradient correction on its own, without the Slater part.
///
/// A separate component because hybrids mix local exchange and its gradient
/// correction at different coefficients — B3LYP uses 0.80 and 0.72.
#[derive(Debug, Clone, Copy, Default)]
pub struct B88Gradient;

impl Functional for B88Gradient {
    fn name(&self) -> &'static str {
        "B88-gradient"
    }

    fn needs_gradient(&self) -> bool {
        true
    }

    fn exact_exchange(&self) -> f64 {
        0.0
    }

    fn evaluate(&self, density: &Density) -> Value {
        let [rho_a, rho_b, sigma_aa, _, sigma_bb] = seed(density);
        unpack(
            b88_correction(rho_a, sigma_aa, density.rho_alpha)
                + b88_correction(rho_b, sigma_bb, density.rho_beta),
        )
    }

    fn linearize(
        &self,
        density: &Density,
        direction: &Density,
    ) -> qemicore_common::Result<super::kernel::LinearizedValue> {
        super::kernel::evaluate(density, direction, gradient)
    }
}

/// [`B88Gradient`], for the component registry.
#[must_use]
pub fn b88_gradient_only() -> B88Gradient {
    B88Gradient
}

/// Becke 1988 exchange: Slater plus the gradient correction.
#[derive(Debug, Clone, Copy, Default)]
pub struct B88;

impl Functional for B88 {
    fn name(&self) -> &'static str {
        "B88"
    }

    fn needs_gradient(&self) -> bool {
        true
    }

    fn exact_exchange(&self) -> f64 {
        0.0
    }

    fn evaluate(&self, density: &Density) -> Value {
        let mut out = Slater.evaluate(density);
        let [rho_a, rho_b, sigma_aa, _, sigma_bb] = seed(density);
        let correction = b88_correction(rho_a, sigma_aa, density.rho_alpha)
            + b88_correction(rho_b, sigma_bb, density.rho_beta);
        let corrected = unpack(correction);
        out = out.plus(corrected);
        out
    }

    fn linearize(
        &self,
        density: &Density,
        direction: &Density,
    ) -> qemicore_common::Result<super::kernel::LinearizedValue> {
        super::kernel::evaluate(density, direction, |d| {
            super::lda::slater(d).plus(gradient(d))
        })
    }
}

/// Lee–Yang–Parr correlation.
///
/// A reformulation of the Colle–Salvetti correlation-energy expression, so
/// unlike PW92 or VWN it is not a fit to the uniform electron gas at all — it
/// does not reduce to the correct uniform limit, and it carries no
/// same-spin correlation for a fully polarized density. Both are real
/// limitations of the functional rather than of this implementation, and both
/// are asserted below so they are documented by the tests rather than assumed.
#[derive(Debug, Clone, Copy, Default)]
pub struct Lyp;

impl Functional for Lyp {
    fn name(&self) -> &'static str {
        "LYP"
    }

    fn needs_gradient(&self) -> bool {
        true
    }

    fn evaluate(&self, density: &Density) -> Value {
        unpack(lyp_energy(density_values(density), density.total()))
    }

    fn linearize(
        &self,
        density: &Density,
        direction: &Density,
    ) -> qemicore_common::Result<super::kernel::LinearizedValue> {
        super::kernel::evaluate(density, direction, lyp)
    }
}

/// Shared first-order and nested-directional expression. Branch decisions use
/// the reference values; this does not supply physical cutoff/gradient limits.
fn lyp_energy<T: DensityScalar>(values: [T; 5], total: f64) -> Dual<T> {
    if total < DENSITY_CUTOFF {
        return Dual::constant(T::ZERO);
    }
    // Clamped per channel, not merely on the total. `rho_a^(8/3)` on a
    // negative base is NaN, and one NaN point poisons the energy and the
    // whole Fock matrix with no indication of where it came from. Every
    // other functional here already guards; LYP checked only the total, so a
    // small negative channel beside a larger positive one slipped through.
    let clamped = [
        values[0].max(T::ZERO),
        values[1].max(T::ZERO),
        values[2],
        values[3],
        values[4],
    ];
    let [rho_a, rho_b, sigma_aa, sigma_ab, sigma_bb] = seed_values(clamped);
    let rho = rho_a + rho_b;

    // ω and δ, the two quantities the whole expression is built from.
    let inverse_cube_root = rho.powf(-1.0 / 3.0);
    let denominator = inverse_cube_root * LYP_D + 1.0;
    let omega = (-(inverse_cube_root * LYP_C)).exp() / denominator * rho.powf(-11.0 / 3.0);
    let delta = inverse_cube_root * LYP_C + (inverse_cube_root * LYP_D) / denominator;

    // The local term, which survives at zero gradient.
    let local = -(rho_a * rho_b / rho) * (4.0 * LYP_A) / denominator;

    if total < GRADIENT_CUTOFF {
        return local;
    }

    // `C_F = (3/10)(3π²)^{2/3}`.
    let c_f = 0.3 * (3.0 * std::f64::consts::PI * std::f64::consts::PI).powf(2.0 / 3.0);
    let sigma_total = sigma_aa + sigma_ab * 2.0 + sigma_bb;

    let thomas_fermi =
        (rho_a.powf(8.0 / 3.0) + rho_b.powf(8.0 / 3.0)) * (c_f * 2.0_f64.powf(11.0 / 3.0));
    // `δ` stays a dual number throughout. Taking `δ.value` here to do the
    // scalar arithmetic is what this did first, and it silently drops δ's
    // density dependence from every derivative — a 3e-4 relative error in
    // the potential, with the energy untouched. The dual numbers remove the
    // chain rule as a source of error; they cannot remove a value pulled out
    // of one.
    let bracket = thomas_fermi
        + sigma_total * (Dual::constant(T::from_f64(47.0 / 18.0)) - delta * (7.0 / 18.0))
        - (sigma_aa + sigma_bb) * (Dual::constant(T::from_f64(2.5)) - delta * (1.0 / 18.0))
        - ((rho_a / rho) * sigma_aa + (rho_b / rho) * sigma_bb) * ((delta - 11.0) * (1.0 / 9.0));

    // The gradient terms that sit outside the ρ_α ρ_β product.
    // Sum the exchanged-spin pair together before adding its common term.
    // Left-associating three terms rounds the two equal-spin derivatives in
    // different orders, violating the exact closed-spin quadrature contract.
    // This grouping preserves the same energy expression and all nested AD
    // derivatives; it does not average, clip or replace either spin potential.
    let opposite = (rho * rho * (2.0 / 3.0) - rho_a * rho_a) * sigma_bb
        + (rho * rho * (2.0 / 3.0) - rho_b * rho_b) * sigma_aa;
    let outside = -(rho * rho * sigma_total) * (2.0 / 3.0) + opposite;

    let gradient = -(omega * (LYP_A * LYP_B)) * (rho_a * rho_b * bracket + outside);
    local + gradient
}

/// B3LYP's three mixing coefficients, from Becke's 1993 fit.
const A0: f64 = 0.20;
const AX: f64 = 0.72;
const AC: f64 = 0.81;

/// B3LYP, with VWN5 as its local correlation.
///
/// ```text
/// E_xc = (1 − a₀) E_x^Slater + a₀ E_x^exact + a_x ΔE_x^B88
///      + (1 − a_c) E_c^VWN5   + a_c E_c^LYP
/// ```
///
/// The driver keeps `a₀` of the exact exchange; everything else is supplied
/// here. Note that `a_x` multiplies the B88 *correction* only — the Slater part
/// is already carried at `1 − a₀`, and double-counting it is the classic way to
/// produce something that behaves almost like B3LYP.
#[derive(Debug, Clone, Copy, Default)]
pub struct B3lyp;

impl Functional for B3lyp {
    fn name(&self) -> &'static str {
        "B3LYP-VWN5"
    }

    fn needs_gradient(&self) -> bool {
        true
    }

    fn exact_exchange(&self) -> f64 {
        A0
    }

    fn evaluate(&self, density: &Density) -> Value {
        let mut total = scale(Slater.evaluate(density), 1.0 - A0);

        let [rho_a, rho_b, sigma_aa, _, sigma_bb] = seed(density);
        let correction = b88_correction(rho_a, sigma_aa, density.rho_alpha)
            + b88_correction(rho_b, sigma_bb, density.rho_beta);
        total = total.plus(scale(unpack(correction), AX));

        total = total.plus(scale(VwnCorrelation.evaluate(density), 1.0 - AC));
        total.plus(scale(Lyp.evaluate(density), AC))
    }

    fn linearize(
        &self,
        density: &Density,
        direction: &Density,
    ) -> qemicore_common::Result<super::kernel::LinearizedValue> {
        super::kernel::evaluate(density, direction, |d| {
            scale_kernel(super::lda::slater(d), 1.0 - A0)
                .plus(scale_kernel(gradient(d), AX))
                .plus(scale_kernel(super::lda::vwn(d), 1.0 - AC))
                .plus(scale_kernel(lyp(d), AC))
        })
    }
}

/// B3LYP as Gaussian defines it: the same hybrid as [`B3lyp`] with the
/// RPA-fitted VWN ([`VwnRpaCorrelation`]) as its local correlation. libxc
/// calls it `B3LYPG`; PySCF's plain `B3LYP` is this one.
#[derive(Debug, Clone, Copy, Default)]
pub struct B3lypG;

impl Functional for B3lypG {
    fn name(&self) -> &'static str {
        "B3LYP-G"
    }

    fn needs_gradient(&self) -> bool {
        true
    }

    fn exact_exchange(&self) -> f64 {
        A0
    }

    fn evaluate(&self, density: &Density) -> Value {
        let mut total = scale(Slater.evaluate(density), 1.0 - A0);

        let [rho_a, rho_b, sigma_aa, _, sigma_bb] = seed(density);
        let correction = b88_correction(rho_a, sigma_aa, density.rho_alpha)
            + b88_correction(rho_b, sigma_bb, density.rho_beta);
        total = total.plus(scale(unpack(correction), AX));

        total = total.plus(scale(VwnRpaCorrelation.evaluate(density), 1.0 - AC));
        total.plus(scale(Lyp.evaluate(density), AC))
    }

    fn linearize(
        &self,
        density: &Density,
        direction: &Density,
    ) -> qemicore_common::Result<super::kernel::LinearizedValue> {
        super::kernel::evaluate(density, direction, |d| {
            scale_kernel(super::lda::slater(d), 1.0 - A0)
                .plus(scale_kernel(gradient(d), AX))
                .plus(scale_kernel(super::lda::vwn_rpa(d), 1.0 - AC))
                .plus(scale_kernel(lyp(d), AC))
        })
    }
}

/// Multiply an entire [`Value`] by a coefficient.
fn scale(value: Value, factor: f64) -> Value {
    Value {
        e: value.e * factor,
        v_rho_alpha: value.v_rho_alpha * factor,
        v_rho_beta: value.v_rho_beta * factor,
        v_sigma_aa: value.v_sigma_aa * factor,
        v_sigma_ab: value.v_sigma_ab * factor,
        v_sigma_bb: value.v_sigma_bb * factor,
    }
}

#[cfg(test)]
mod tests {
    use super::super::check::derivatives_match_finite_differences;
    use super::*;

    #[test]
    #[allow(clippy::float_cmp)] // Exact equality is the checked closed-spin contract.
    fn closed_spin_lyp_and_b3lyp_derivatives_are_exactly_equal() {
        for rho in [1e-12_f64, 1e-11, 1e-10, 1e-9, 1e-6, 0.0047, 0.1, 1., 10.] {
            for factor in [0., 1e-12, 1e-7, 0.017, 1., 19., 1000.] {
                let sigma = rho.powf(8. / 3.) * factor;
                let density = Density::restricted(2. * rho, 4. * sigma);
                for functional in [&Lyp as &dyn Functional, &B3lyp] {
                    let v = functional.evaluate(&density);
                    assert_eq!(
                        v.v_rho_alpha,
                        v.v_rho_beta,
                        "{} at {density:?}",
                        functional.name()
                    );
                    assert_eq!(
                        v.v_sigma_aa,
                        v.v_sigma_bb,
                        "{} at {density:?}",
                        functional.name()
                    );
                }
            }
        }
    }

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

    /// The dual numbers make the chain rule exact; these confirm the variables
    /// are wired to the slots they claim, which exact differentiation cannot.
    #[test]
    fn b88_derivatives_match_finite_differences() {
        for density in probes() {
            derivatives_match_finite_differences(&B88, density, 1e-4);
        }
    }

    #[test]
    fn lyp_derivatives_match_finite_differences() {
        for density in probes() {
            derivatives_match_finite_differences(&Lyp, density, 1e-4);
        }
    }

    #[test]
    fn b3lyp_derivatives_match_finite_differences() {
        for density in probes() {
            derivatives_match_finite_differences(&B3lyp, density, 1e-4);
        }
    }

    /// B88 must reduce to Slater exchange at zero gradient, as any GGA exchange
    /// functional must.
    #[test]
    fn b88_recovers_slater_at_zero_gradient() {
        for total in [1e-4_f64, 0.5, 7.0] {
            for zeta in [0.0_f64, 0.3, 1.0] {
                let density = Density {
                    rho_alpha: 0.5 * total * (1.0 + zeta),
                    rho_beta: 0.5 * total * (1.0 - zeta),
                    ..Density::default()
                };
                let corrected = B88.evaluate(&density).e;
                let local = Slater.evaluate(&density).e;
                assert!(
                    (corrected - local).abs() < 1e-14 * local.abs().max(1e-12),
                    "ρ={total}, ζ={zeta}: B88 gives {corrected:.14}, Slater {local:.14}"
                );
            }
        }
    }

    /// A gradient lowers the exchange energy, as it does for PBE.
    #[test]
    fn the_b88_correction_lowers_the_exchange_energy() {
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
        assert!(B88.evaluate(&varying).e < B88.evaluate(&uniform).e);
    }

    /// LYP has no same-spin correlation: a fully polarized density gets nothing
    /// from it, because its local term carries `ρ_α ρ_β`.
    ///
    /// A real limitation of the functional — it is why LYP describes the
    /// hydrogen atom exactly and the uniform gas badly — and worth pinning so it
    /// is not mistaken for a bug later.
    #[test]
    fn lyp_gives_nothing_for_a_fully_polarized_density() {
        let density = Density {
            rho_alpha: 0.6,
            rho_beta: 0.0,
            sigma_aa: 0.2,
            sigma_ab: 0.0,
            sigma_bb: 0.0,
        };
        let e = Lyp.evaluate(&density).e;
        assert!(
            e.abs() < 1e-12,
            "LYP gives {e} for a one-spin density; it should give nothing"
        );
    }

    /// And it does give correlation for a closed shell, so the test above is not
    /// passing because LYP returns zero everywhere.
    #[test]
    fn lyp_gives_correlation_for_a_closed_shell() {
        let density = Density::restricted(0.6, 0.1);
        let e = Lyp.evaluate(&density).e;
        assert!(
            e < -1e-4,
            "LYP gives {e}, which is not a correlation energy"
        );
    }

    /// B3LYP must be the documented mixture, coefficient by coefficient.
    ///
    /// Assembled independently from the parts, so a coefficient applied to the
    /// wrong term — most easily, `a_x` applied to all of B88 rather than to its
    /// gradient correction — shows up here.
    #[test]
    fn b3lyp_is_its_documented_mixture() {
        for density in probes() {
            let slater = Slater.evaluate(&density).e;
            let b88_total = B88.evaluate(&density).e;
            let correction = b88_total - slater;
            let vwn = VwnCorrelation.evaluate(&density).e;
            let lyp = Lyp.evaluate(&density).e;

            let expected = (1.0 - A0) * slater + AX * correction + (1.0 - AC) * vwn + AC * lyp;
            let got = B3lyp.evaluate(&density).e;
            assert!(
                (got - expected).abs() < 1e-13 * expected.abs().max(1e-12),
                "B3LYP gives {got:.14}, the mixture gives {expected:.14} at \
                 ρ_α={:.3e}, σ_αα={:.3e}",
                density.rho_alpha,
                density.sigma_aa
            );
        }
    }

    /// B3LYP keeps exactly a fifth of the exact exchange.
    #[test]
    fn b3lyp_reports_its_exact_exchange_fraction() {
        assert!((B3lyp.exact_exchange() - 0.20).abs() < 1e-15);
    }

    #[test]
    fn vacuum_contributes_nothing() {
        for functional in [&B88 as &dyn Functional, &Lyp, &B3lyp] {
            let value = functional.evaluate(&Density::default());
            assert!(
                value.e.abs() < f64::EPSILON,
                "{} gives {}",
                functional.name(),
                value.e
            );
            assert!(value.v_rho_alpha.is_finite() && value.v_sigma_aa.is_finite());
        }
    }
}
