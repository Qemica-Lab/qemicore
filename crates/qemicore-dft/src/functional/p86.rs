//! Perdew's 1986 gradient-corrected correlation (P86).
//!
//! ```text
//! E_c = E_c^PZ81 + ∫ C(n) e^{−Φ} |∇n|² / (d n^{4/3})
//! C(n) = 0.001667 + (0.002568 + α rs + β rs²) / (1 + γ rs + δ rs² + 10⁴ β rs³)
//! Φ = 1.745 f̃ [C(∞)/C(n)] |∇n| / n^{7/6},   f̃ = 0.11,   C(∞) = 0.004235
//! d = 2^{1/3} √( ((1+ζ)/2)^{5/3} + ((1−ζ)/2)^{5/3} )
//! α = 0.023266, β = 7.389·10⁻⁶, γ = 8.723, δ = 0.472
//! ```
//!
//! with `n = ρ_α + ρ_β`, `|∇n|² = σ_αα + 2σ_αβ + σ_ββ` and `rs` the
//! Wigner–Seitz radius (Perdew, Phys. Rev. B 33, 8822 (1986); erratum 34,
//! 7406). The local part is the Perdew–Zunger 1981 parametrization
//! ([`super::lda::Pz81Correlation`]), the one the paper builds on. This is
//! libxc's `GGA_C_P86`: the constants above were read from libxc 7.0.0's
//! `gga_c_p86` parameter set (`1.745·0.11` for the prefactor of `Φ`, the
//! paper's rounded `(9π)^{1/6}`, not the exact value of the `_FT` variant)
//! and the functional is checked pointwise against it
//! (`tests/libxc_points.rs`).
//!
//! # Which local correlation
//!
//! Programs differ in what they put under the gradient correction: PZ81
//! (Gaussian, Q-Chem, libxc's `GGA_C_P86`), VWN5 (MOLPRO, libxc's
//! `GGA_C_P86VWN`) or PW92 (ORCA's default), as Mehta, Santra and Martin
//! record (arXiv:2211.03105). Functionals fitted with one pairing — the
//! revDSD-PBEP86 double hybrids were fitted in Q-Chem with PZ81 — are not
//! the same functional with another. [`P86`] is the PZ81 pairing;
//! [`P86Gradient`] is the gradient correction alone, so a mixture can state
//! another local part explicitly.
//!
//! # Derivatives
//!
//! The gradient correction is written once over dual numbers
//! ([`super::dual`]), so the first derivatives the Fock matrix needs and the
//! directional second derivatives of the response kernel come from the same
//! expression. `Φ` depends on `|∇n|`, not `|∇n|²`: the energy density behaves
//! as `σ − k σ^{3/2}` at small gradient, its first derivative with respect to
//! `σ` is finite at `σ = 0` (the value returned there) and its second is
//! not. The kernel at an exactly zero gradient therefore omits the
//! `σ^{3/2}` term, whose contribution to the response in terms of `∇n`
//! vanishes there.

use super::b3lyp::{density_values, seed_values, unpack};
use super::dual::{DensityScalar, Dual};
use super::lda::pz81;
use super::{DENSITY_CUTOFF, Density, Functional, Value};

/// Below this total density the gradient correction is dropped, as the other
/// gradient-corrected functionals here do.
const GRADIENT_CUTOFF: f64 = 1e-10;

/// The rational function `C(n)` of the paper's equation 6.
const C_CONSTANT: f64 = 0.001_667;
const C_NUMERATOR: f64 = 0.002_568;
const C_ALPHA: f64 = 0.023_266;
const C_BETA: f64 = 7.389e-6;
const C_GAMMA: f64 = 8.723;
const C_DELTA: f64 = 0.472;

/// The prefactor of `Φ`: the paper's `1.745 f̃` with `f̃ = 0.11`.
const PHI_PREFACTOR: f64 = 1.745 * 0.11;

/// The gradient correction as a dual number over `(ρ_α, ρ_β, σ_αα, σ_αβ,
/// σ_ββ)`. Branch decisions use the reference values.
fn gradient_energy<T: DensityScalar>(values: [T; 5], total: f64) -> Dual<T> {
    if total < GRADIENT_CUTOFF {
        return Dual::constant(T::ZERO);
    }
    // Clamped per channel: a slightly negative spin density beside a larger
    // positive one is quadrature noise, and a fractional power of it is NaN.
    let clamped = [
        values[0].max(T::ZERO),
        values[1].max(T::ZERO),
        values[2],
        values[3],
        values[4],
    ];
    let [rho_a, rho_b, sigma_aa, sigma_ab, sigma_bb] = seed_values(clamped);
    let rho = rho_a + rho_b;
    if rho.value.value() < GRADIENT_CUTOFF {
        return Dual::constant(T::ZERO);
    }
    let sigma = sigma_aa + sigma_ab * 2.0 + sigma_bb;

    // rs = (3 / 4πn)^{1/3}.
    let rs = rho.powf(-1.0 / 3.0) * (3.0 / (4.0 * std::f64::consts::PI)).cbrt();
    let rs2 = rs * rs;
    let c = (rs * C_ALPHA + rs2 * C_BETA + C_NUMERATOR)
        / (rs * C_GAMMA + rs2 * C_DELTA + rs2 * rs * (1.0e4 * C_BETA) + 1.0)
        + C_CONSTANT;

    // Φ ∝ |∇n|. `Dual::sqrt` of a non-positive number is the constant zero,
    // so a zero (or noise-negative) gradient gives Φ = 0 and the finite
    // small-gradient limit of every first derivative.
    let phi = (Dual::constant(T::from_f64(C_CONSTANT + C_NUMERATOR)) / c)
        * sigma.sqrt()
        * rho.powf(-7.0 / 6.0)
        * PHI_PREFACTOR;

    // d n^{4/3} = 2^{1/3} √(ρ_α^{5/3} + ρ_β^{5/3}) n^{1/2}, from
    // ((1 ± ζ)/2)^{5/3} = (ρ_σ/n)^{5/3}.
    let spin = (rho_a.powf(5.0 / 3.0) + rho_b.powf(5.0 / 3.0)).sqrt() * 2.0_f64.cbrt();
    sigma * (-phi).exp() * c / (spin * rho.sqrt())
}

pub(super) fn gradient<T: DensityScalar>(density: &Density<T>) -> Value<T> {
    unpack(gradient_energy(
        density_values(density),
        density.total().value(),
    ))
}

pub(super) fn p86<T: DensityScalar>(density: &Density<T>) -> Value<T> {
    if density.total().value() < DENSITY_CUTOFF {
        return Value::default();
    }
    pz81(density).plus(gradient(density))
}

/// Perdew 1986 correlation: PZ81 local correlation plus the gradient
/// correction. libxc's `GGA_C_P86`.
#[derive(Debug, Clone, Copy, Default)]
pub struct P86;

impl Functional for P86 {
    fn name(&self) -> &'static str {
        "P86"
    }

    fn needs_gradient(&self) -> bool {
        true
    }

    fn evaluate(&self, density: &Density) -> Value {
        p86(density)
    }

    fn linearize(
        &self,
        density: &Density,
        direction: &Density,
    ) -> qemicore_common::Result<super::kernel::LinearizedValue> {
        super::kernel::evaluate(density, direction, p86)
    }
}

/// The P86 gradient correction on its own, without a local correlation.
///
/// A separate component so that a mixture can pair it with a local
/// correlation other than PZ81 and say so, rather than have the pairing
/// decided silently.
#[derive(Debug, Clone, Copy, Default)]
pub struct P86Gradient;

impl Functional for P86Gradient {
    fn name(&self) -> &'static str {
        "P86-gradient"
    }

    fn needs_gradient(&self) -> bool {
        true
    }

    fn evaluate(&self, density: &Density) -> Value {
        gradient(density)
    }

    fn linearize(
        &self,
        density: &Density,
        direction: &Density,
    ) -> qemicore_common::Result<super::kernel::LinearizedValue> {
        super::kernel::evaluate(density, direction, gradient)
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)] // Exact zeros: a zero gradient, and the energy it gives.
mod tests {
    use super::super::check::derivatives_match_finite_differences;
    use super::super::lda::Pz81Correlation;
    use super::*;

    /// Densities from the tail to a core, closed shell to fully polarized,
    /// zero to strong gradients, with the two spin gradients parallel.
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

    /// Every returned first derivative against a fourth-order central
    /// difference of the energy density.
    ///
    /// Not the crate's shared second-order check: where the correction is
    /// strongly damped (`Φ` of ten or more, in the low-density tail) the
    /// energy density goes as `σ e^{−k√σ}`, whose higher derivatives are
    /// large enough that a second-order stencil with a `1e-3` relative step
    /// is itself wrong by `2e-4` — it reports its own truncation error, not
    /// the derivative's. The five-point stencil's error there is below
    /// `1e-8`. The gradient correction is also checked on its own, where no
    /// local part hides it.
    fn derivatives_match_five_point_differences(functional: &dyn Functional, density: Density) {
        let analytic = functional.evaluate(&density);
        let fields = [
            (
                density.rho_alpha,
                analytic.v_rho_alpha,
                1e-4,
                100.0 * DENSITY_CUTOFF,
            ),
            (
                density.rho_beta,
                analytic.v_rho_beta,
                1e-4,
                100.0 * DENSITY_CUTOFF,
            ),
            (density.sigma_aa, analytic.v_sigma_aa, 1e-3, 1e-14),
            (density.sigma_ab, analytic.v_sigma_ab, 1e-3, 1e-14),
            (density.sigma_bb, analytic.v_sigma_bb, 1e-3, 1e-14),
        ];
        for (index, (current, want, relative, floor)) in fields.into_iter().enumerate() {
            if current.abs() < floor || (index >= 2 && !functional.needs_gradient()) {
                continue;
            }
            let h = relative * current.abs();
            let at = |steps: f64| {
                let mut d = density;
                let slot = match index {
                    0 => &mut d.rho_alpha,
                    1 => &mut d.rho_beta,
                    2 => &mut d.sigma_aa,
                    3 => &mut d.sigma_ab,
                    _ => &mut d.sigma_bb,
                };
                *slot += steps * h;
                functional.evaluate(&d).e
            };
            let numeric = (8.0 * (at(1.0) - at(-1.0)) - (at(2.0) - at(-2.0))) / (12.0 * h);
            let scale = numeric.abs().max(want.abs());
            // The stencil's own rounding: `e` is known to a few ulps and is
            // divided by the step. In the tail the damped correction is
            // twelve orders below the local part it is added to, and this is
            // what limits the comparison there.
            let rounding = 8.0 * f64::EPSILON * analytic.e.abs() / h;
            assert!(
                (want - numeric).abs() < 1e-6 * scale + rounding + 1e-13,
                "{}: derivative {index} is {want:.12e} but the difference gives {numeric:.12e} \
                 at {density:?}",
                functional.name()
            );
        }
    }

    #[test]
    fn p86_derivatives_match_finite_differences() {
        for density in probes() {
            derivatives_match_five_point_differences(&P86, density);
            derivatives_match_five_point_differences(&P86Gradient, density);
        }
    }

    /// The local part alone passes the crate's shared second-order check.
    #[test]
    fn pz81_derivatives_match_finite_differences() {
        for density in probes() {
            derivatives_match_finite_differences(&Pz81Correlation, density, 1e-5);
            derivatives_match_five_point_differences(&Pz81Correlation, density);
        }
    }

    /// At zero gradient P86 is its local part, and the combined functional is
    /// the sum of the two components everywhere.
    #[test]
    fn a_uniform_density_recovers_pz81_and_the_parts_add() {
        for density in probes() {
            let whole = P86.evaluate(&density);
            let local = Pz81Correlation.evaluate(&density);
            let correction = P86Gradient.evaluate(&density);
            assert_eq!(whole.e.to_bits(), (local.e + correction.e).to_bits());
            if density.sigma_aa == 0.0 && density.sigma_bb == 0.0 {
                assert_eq!(whole.e.to_bits(), local.e.to_bits());
                assert_eq!(whole.v_rho_alpha.to_bits(), local.v_rho_alpha.to_bits());
            }
        }
    }

    /// The correction is positive (it removes part of the local correlation
    /// energy) and is damped by `e^{−Φ}` at large gradients: per unit `σ` it
    /// falls as the gradient grows.
    #[test]
    fn the_gradient_correction_raises_the_energy_and_is_damped() {
        let at = |sigma: f64| P86Gradient.evaluate(&Density::restricted(0.3, sigma)).e;
        let (weak, strong) = (at(1e-4), at(10.0));
        assert!(weak > 0.0 && strong > 0.0);
        assert!(strong / 10.0 < weak / 1e-4);
    }

    /// The zero-gradient value of `∂e/∂σ` is the finite limit
    /// `C(n) / (d n^{4/3})`, not zero and not a NaN.
    #[test]
    fn the_sigma_derivative_has_its_limit_at_zero_gradient() {
        let rho = 0.3_f64;
        let zero = P86Gradient.evaluate(&Density::restricted(rho, 0.0));
        let near = P86Gradient.evaluate(&Density::restricted(rho, 1e-14));
        assert_eq!(zero.e, 0.0);
        assert!(zero.v_sigma_aa > 0.0);
        assert!((zero.v_sigma_aa - near.v_sigma_aa).abs() < 1e-6 * zero.v_sigma_aa);
        // The three σ derivatives are those of |∇n|² = σ_αα + 2σ_αβ + σ_ββ.
        assert!((zero.v_sigma_ab - 2.0 * zero.v_sigma_aa).abs() < 1e-15);
        assert_eq!(zero.v_sigma_aa.to_bits(), zero.v_sigma_bb.to_bits());
    }

    /// The two PZ81 forms do not meet exactly at `rs = 1` with the printed
    /// constants; the step is the documented few 1e-5 Hartree per electron.
    #[test]
    fn pz81_steps_by_the_documented_amount_at_rs_one() {
        let rho_at = |rs: f64| 3.0 / (4.0 * std::f64::consts::PI * rs.powi(3));
        let per_electron = |rs: f64| {
            let rho = rho_at(rs);
            Pz81Correlation.evaluate(&Density::restricted(rho, 0.0)).e / rho
        };
        let step = per_electron(1.0 + 1e-9) - per_electron(1.0 - 1e-9);
        assert!(step.abs() > 1e-5 && step.abs() < 1e-4, "step {step:e}");
    }

    /// The analytic response is the directional derivative of the potential.
    #[test]
    fn the_linearized_potential_matches_a_difference_of_potentials() {
        let density = Density {
            rho_alpha: 0.21,
            rho_beta: 0.13,
            sigma_aa: 0.05,
            sigma_ab: 0.02,
            sigma_bb: 0.03,
        };
        let direction = Density {
            rho_alpha: 0.3,
            rho_beta: -0.2,
            sigma_aa: 0.1,
            sigma_ab: -0.05,
            sigma_bb: 0.07,
        };
        let h = 1e-6;
        let shifted = |sign: f64| Density {
            rho_alpha: density.rho_alpha + sign * h * direction.rho_alpha,
            rho_beta: density.rho_beta + sign * h * direction.rho_beta,
            sigma_aa: density.sigma_aa + sign * h * direction.sigma_aa,
            sigma_ab: density.sigma_ab + sign * h * direction.sigma_ab,
            sigma_bb: density.sigma_bb + sign * h * direction.sigma_bb,
        };
        for functional in [&P86 as &dyn Functional, &P86Gradient, &Pz81Correlation] {
            let analytic = functional.linearize(&density, &direction).unwrap();
            let (plus, minus) = (
                functional.evaluate(&shifted(1.0)),
                functional.evaluate(&shifted(-1.0)),
            );
            let here = functional.evaluate(&density);
            assert_eq!(analytic.potential.e.to_bits(), here.e.to_bits());
            for (got, hi, lo) in [
                (analytic.change.e, plus.e, minus.e),
                (
                    analytic.change.v_rho_alpha,
                    plus.v_rho_alpha,
                    minus.v_rho_alpha,
                ),
                (
                    analytic.change.v_rho_beta,
                    plus.v_rho_beta,
                    minus.v_rho_beta,
                ),
                (
                    analytic.change.v_sigma_aa,
                    plus.v_sigma_aa,
                    minus.v_sigma_aa,
                ),
                (
                    analytic.change.v_sigma_ab,
                    plus.v_sigma_ab,
                    minus.v_sigma_ab,
                ),
                (
                    analytic.change.v_sigma_bb,
                    plus.v_sigma_bb,
                    minus.v_sigma_bb,
                ),
            ] {
                let numeric = (hi - lo) / (2.0 * h);
                assert!(
                    (got - numeric).abs() < 1e-6 * numeric.abs().max(1e-3),
                    "{}: {got:e} against {numeric:e}",
                    functional.name()
                );
            }
        }
    }

    /// A slightly negative spin channel is quadrature noise and must not
    /// produce a non-finite value.
    #[test]
    fn a_negative_spin_channel_stays_finite() {
        for density in [
            Density {
                rho_alpha: -1e-9,
                rho_beta: 1e-3,
                sigma_aa: 1e-8,
                sigma_ab: -1e-8,
                sigma_bb: 1e-6,
            },
            Density {
                rho_alpha: -1e-14,
                rho_beta: -1e-14,
                ..Density::default()
            },
            Density {
                rho_alpha: 1e-3,
                rho_beta: 1e-3,
                sigma_aa: 1e-8,
                sigma_ab: -2e-8,
                sigma_bb: 1e-8,
            },
        ] {
            for functional in [&P86 as &dyn Functional, &P86Gradient, &Pz81Correlation] {
                let v = functional.evaluate(&density);
                for x in [
                    v.e,
                    v.v_rho_alpha,
                    v.v_rho_beta,
                    v.v_sigma_aa,
                    v.v_sigma_ab,
                    v.v_sigma_bb,
                ] {
                    assert!(x.is_finite(), "{}", functional.name());
                }
            }
        }
    }
}
