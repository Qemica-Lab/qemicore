//! One-dimensional tunnelling corrections to a transition-state-theory rate.
//!
//! Transition-state theory counts a system as reacted when it crosses the
//! saddle classically. A light particle also passes *through* the barrier
//! below its top and is reflected above it; the transmission coefficient
//! `κ(T)` is the ratio of the quantum to the classical thermal flux along the
//! reaction coordinate, and it multiplies the rate.
//!
//! # Wigner
//!
//! `κ = 1 + u²/24` with `u = hν‡/k_BT`: the leading quantum correction, which
//! sees the barrier only through its curvature at the top. It is the first term
//! of the parabolic-barrier result `(u/2)/sin(u/2) = 1 + u²/24 + 7u⁴/5760 + …`,
//! which states its own range: a warning is attached once the next term reaches
//! a tenth of the one kept, `u² > 24/7` ([`WIGNER_WARNING_REDUCED_FREQUENCY_SQUARED`]),
//! and the parabolic series it truncates diverges at `u = 2π`.
//!
//! # Eckart
//!
//! The Eckart potential `V(x) = A y/(1+y) + B y/(1+y)²`, `y = exp(x/a)`, rises
//! from `0` to a maximum `V₁ = (A+B)²/4B` and falls to `A`. Three numbers fix
//! it — the forward barrier `V₁`, the reverse barrier `V₂ = V₁ − A` and the
//! curvature at the top — and its transmission probability is known in closed
//! form (Eckart 1930). Fitting the curvature to the saddle's imaginary
//! frequency `ν‡` makes the reduced mass drop out, so with `hν‡` in energy
//! units
//!
//! ```text
//! C = (hν‡)²/16 · (V₁^{-1/2} + V₂^{-1/2})²
//! x = π√(E/C),  y = π√((E − A)/C),  d = π√(16 V₁V₂/(hν‡)² − 1)
//! P(E) = 2 sinh x sinh y / (cosh(x + y) + cosh d)
//! ```
//!
//! for an energy `E` above the reactant asymptote, zero below the higher of the
//! two asymptotes (when the square root under `d` is negative, `cosh d` is the
//! cosine of its modulus). This is the Johnston–Heicklen (1962) formulation in
//! other symbols. The barriers are **zero-point-corrected**: differences of
//! `E_elec + ZPE`, the vibrationally adiabatic ground-state heights.
//!
//! The thermal average is
//!
//! ```text
//! κ(T) = (1/k_BT) ∫ P(E) exp(−(E − V₁)/k_BT) dE
//! ```
//!
//! from the higher asymptote upward, evaluated by adaptive 16-point
//! Gauss–Legendre quadrature (private `quadrature` module) in the variable
//! `s = √ε`, with `ε` the energy above the higher asymptote — which removes the
//! square-root onset of `P` at threshold — over panels that halve in width
//! toward the barrier top down to `hν‡/2π`, the width over which `P` switches
//! on. The upper limit is [`TAIL_CUTOFF`] thermal energies above the top, where
//! the neglected tail is below `e⁻⁴⁰`.
//!
//! # Forward and reverse are the same number
//!
//! Every quantity above is symmetric under exchanging `V₁` and `V₂` once the
//! energy is measured from the higher asymptote, and the code evaluates it in
//! exactly that form. `κ` is therefore *bitwise* identical for a reaction and
//! its reverse, which is what detailed balance requires of it.
//!
//! # What neither is
//!
//! Both are one-dimensional and ignore corner cutting; neither is a substitute
//! for a multidimensional treatment at low temperature. Below the crossover
//! temperature `T_c = hν‡/2πk_B` (`u > 2π`) the rate is dominated by tunnelling
//! and a warning says so.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::WAVENUMBERS_PER_HARTREE;

use super::quadrature::integrate;
use super::{Warning, invalid, kt};

/// `u²` above which the Wigner correction carries a validity warning: where
/// the next term of the parabolic series, `7u⁴/5760`, is a tenth of `u²/24`.
pub const WIGNER_WARNING_REDUCED_FREQUENCY_SQUARED: f64 = 24.0 / 7.0;

/// Upper limit of the Eckart thermal average, in thermal energies above the
/// barrier top.
pub const TAIL_CUTOFF: f64 = 40.0;

/// Which correction to apply, with the data it needs.
///
/// Wavenumbers follow this engine's convention for an imaginary mode: in cm⁻¹
/// and **negative**. Barriers are zero-point-corrected, in Hartree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Model {
    /// No correction: `κ = 1`.
    None,
    /// The Wigner correction.
    Wigner {
        /// The saddle's imaginary wavenumber, cm⁻¹, negative.
        imaginary_wavenumber: f64,
    },
    /// The thermally averaged Eckart transmission.
    Eckart {
        /// The saddle's imaginary wavenumber, cm⁻¹, negative.
        imaginary_wavenumber: f64,
        /// Barrier from the reactant side, Hartree, positive.
        forward_barrier: f64,
        /// Barrier from the product side, Hartree, positive.
        reverse_barrier: f64,
    },
}

/// A transmission coefficient and what is known about its validity.
#[derive(Debug, Clone, PartialEq)]
pub struct Correction {
    /// The model that produced it.
    pub model: Model,
    /// The transmission coefficient `κ(T)`.
    pub kappa: f64,
    /// `u = hν‡/k_BT`; `None` without a correction.
    pub reduced_frequency: Option<f64>,
    /// Integrand evaluations the thermal average used; zero without one.
    pub evaluations: usize,
    /// The quadrature's own error estimate on `κ`; zero without one.
    pub quadrature_error: f64,
    /// Validity statements: `TUNNEL_WIGNER_RANGE`, `TUNNEL_BELOW_CROSSOVER`.
    pub warnings: Vec<Warning>,
}

/// The transmission coefficient of `model` at `temperature`.
///
/// # Errors
/// Returns [`qemicore_common::QError::InvalidInput`] for a non-positive or
/// non-finite temperature, a wavenumber that is not negative and finite — an
/// imaginary frequency that is not imaginary — or a non-positive barrier;
/// [`qemicore_common::QError::Numeric`] when the thermal average does not
/// converge or is not finite; and propagates cancellation.
pub fn run(ctx: &Ctx, model: Model, temperature: f64) -> Result<Correction> {
    ctx.check_cancelled()?;
    if !(temperature.is_finite() && temperature > 0.0) {
        return Err(invalid(
            "tunnelling.temperature",
            format!("the temperature must be positive and finite, got {temperature} K"),
        ));
    }
    let kt = kt(temperature);
    let mut correction = Correction {
        model,
        kappa: 1.0,
        reduced_frequency: None,
        evaluations: 0,
        quadrature_error: 0.0,
        warnings: Vec::new(),
    };
    let u = match model {
        Model::None => return Ok(correction),
        Model::Wigner {
            imaginary_wavenumber,
        } => {
            let u = quantum(imaginary_wavenumber)? / kt;
            correction.kappa = wigner(u);
            if u * u > WIGNER_WARNING_REDUCED_FREQUENCY_SQUARED {
                correction.warnings.push(Warning {
                    code: "TUNNEL_WIGNER_RANGE",
                    message: format!(
                        "hν‡/kT = {u:.3} is beyond the range of the Wigner correction (u² ≤ \
                         24/7): the next term of the series it truncates exceeds a tenth of the \
                         term kept. Use the Eckart correction"
                    ),
                });
            }
            u
        }
        Model::Eckart {
            imaginary_wavenumber,
            forward_barrier,
            reverse_barrier,
        } => {
            let quantum = quantum(imaginary_wavenumber)?;
            let barrier = Eckart::new(quantum, forward_barrier, reverse_barrier)?;
            let average = barrier.thermal_average(ctx, kt)?;
            correction.kappa = average.value;
            correction.evaluations = average.evaluations;
            correction.quadrature_error = average.error_estimate;
            quantum / kt
        }
    };
    correction.reduced_frequency = Some(u);
    if u > std::f64::consts::TAU {
        correction.warnings.push(Warning {
            code: "TUNNEL_BELOW_CROSSOVER",
            message: format!(
                "hν‡/kT = {u:.3} exceeds 2π: {temperature} K is below the crossover temperature \
                 and the rate is dominated by tunnelling, where a one-dimensional correction is \
                 qualitative"
            ),
        });
    }
    if !(correction.kappa.is_finite() && correction.kappa > 0.0) {
        return Err(qemicore_common::QError::Numeric {
            operation: "answers.tunnelling".into(),
            message: format!("the transmission coefficient is {}", correction.kappa),
        });
    }
    Ok(correction)
}

/// The Wigner transmission coefficient `1 + u²/24` at `u = hν‡/k_BT`.
#[must_use]
pub fn wigner(reduced_frequency: f64) -> f64 {
    1.0 + reduced_frequency * reduced_frequency / 24.0
}

/// The Eckart transmission probability at `energy` above the reactant
/// asymptote, Hartree, for the barrier fitted to these three numbers.
///
/// Zero at or below the higher of the two asymptotes.
///
/// # Errors
/// As [`run`], for the wavenumber and the barriers.
pub fn eckart_transmission(
    energy: f64,
    imaginary_wavenumber: f64,
    forward_barrier: f64,
    reverse_barrier: f64,
) -> Result<f64> {
    let barrier = Eckart::new(
        quantum(imaginary_wavenumber)?,
        forward_barrier,
        reverse_barrier,
    )?;
    if !energy.is_finite() {
        return Err(invalid(
            "tunnelling.energy",
            format!("the energy must be finite, got {energy}"),
        ));
    }
    // The product asymptote sits at `forward − reverse` above the reactant one.
    let above = energy - (forward_barrier - reverse_barrier).max(0.0);
    Ok(if above > 0.0 {
        barrier.ln_transmission(above).exp()
    } else {
        0.0
    })
}

/// `hν‡` in Hartree from an imaginary wavenumber in cm⁻¹.
fn quantum(imaginary_wavenumber: f64) -> Result<f64> {
    if imaginary_wavenumber.is_finite() && imaginary_wavenumber < 0.0 {
        Ok(-imaginary_wavenumber / WAVENUMBERS_PER_HARTREE)
    } else {
        Err(invalid(
            "tunnelling.imaginary_wavenumber",
            format!(
                "the reaction coordinate's wavenumber must be imaginary, which this engine \
                 writes as a negative number of cm⁻¹; got {imaginary_wavenumber}. A structure \
                 whose lowest mode is real is not a saddle"
            ),
        ))
    }
}

/// The barrier in the symmetric form: energies from the higher asymptote.
struct Eckart {
    /// The smaller barrier — the top above the higher asymptote.
    top: f64,
    /// `|V₁ − V₂|`, the gap between the asymptotes.
    gap: f64,
    /// `hν‡`.
    quantum: f64,
    /// `C`.
    scale: f64,
    /// `16 V₁V₂/(hν‡)² − 1`; its sign chooses `cosh` or `cos`.
    width_squared: f64,
}

impl Eckart {
    fn new(quantum: f64, forward: f64, reverse: f64) -> Result<Self> {
        for (name, value) in [("forward_barrier", forward), ("reverse_barrier", reverse)] {
            if !(value.is_finite() && value > 0.0) {
                return Err(invalid(
                    &format!("tunnelling.{name}"),
                    format!(
                        "the zero-point-corrected barrier must be positive and finite, got \
                         {value} Ha; the Eckart potential has a maximum above both asymptotes"
                    ),
                ));
            }
        }
        let root_sum = forward.sqrt().recip() + reverse.sqrt().recip();
        Ok(Self {
            top: forward.min(reverse),
            gap: (forward - reverse).abs(),
            quantum,
            scale: quantum * quantum / 16.0 * root_sum * root_sum,
            width_squared: 16.0 * (forward * reverse) / (quantum * quantum) - 1.0,
        })
    }

    /// `ln P` at `above > 0` over the higher asymptote.
    ///
    /// Written as `(1 − e^{−2x})(1 − e^{−2y}) / (1 + e^{−2(x+y)} + e^{d−(x+y)}(1 + e^{−2d}))`
    /// — `2 sinh x sinh y / (cosh(x+y) + cosh d)` with `e^{x+y}/2` divided out
    /// — and in logarithms, so that neither the vanishing probability deep
    /// under the barrier nor the Boltzmann factor it is multiplied by
    /// overflows on its own.
    fn ln_transmission(&self, above: f64) -> f64 {
        let pi = std::f64::consts::PI;
        let x = pi * (above / self.scale).sqrt();
        let y = pi * ((above + self.gap) / self.scale).sqrt();
        let sum = x + y;
        let numerator = (-(-2.0 * x).exp_m1()).ln() + (-(-2.0 * y).exp_m1()).ln();
        let leading = 1.0 + (-2.0 * sum).exp();
        let denominator = if self.width_squared >= 0.0 {
            let d = pi * self.width_squared.sqrt();
            let shift = (d - sum).max(0.0);
            shift
                + (leading * (-shift).exp() + (d - sum - shift).exp() * (1.0 + (-2.0 * d).exp()))
                    .ln()
        } else {
            let theta = pi * (-self.width_squared).sqrt();
            (leading + 2.0 * theta.cos() * (-sum).exp()).ln()
        };
        numerator - denominator
    }

    /// `κ(T)` by quadrature in `s = √ε`.
    fn thermal_average(&self, ctx: &Ctx, kt: f64) -> Result<super::quadrature::Integral> {
        let ceiling = self.top + TAIL_CUTOFF * kt;
        // Panels that halve toward the top down to the switching width.
        let mut energies = vec![0.0, self.top, ceiling];
        let mut reach = self.quantum / std::f64::consts::TAU;
        while reach < ceiling {
            energies.extend([self.top - reach, self.top + reach]);
            reach *= 2.0;
        }
        let mut breakpoints: Vec<f64> = energies
            .into_iter()
            .filter(|e| (0.0..=ceiling).contains(e))
            .map(f64::sqrt)
            .collect();
        breakpoints.sort_by(f64::total_cmp);
        breakpoints.dedup_by(|later, earlier| *later - *earlier <= 1e-12 * *later);
        let integrand = |s: f64| {
            let above = s * s;
            if above <= 0.0 {
                return 0.0;
            }
            (self.ln_transmission(above) + (self.top - above) / kt).exp() * 2.0 * s / kt
        };
        integrate(ctx, "answers.tunnelling.eckart", &integrand, &breakpoints)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_common::QError;

    const KCAL: f64 = 1.0 / 627.509_474_063_1;

    #[test]
    fn wigner_is_its_formula_and_warns_past_its_range() {
        let ctx = Ctx::new();
        // 1000i cm⁻¹ at 1000 K: u = hcν̃/kT with hc/k = 1.438 776 877 cm·K.
        let u = 1.438_776_877 * 1000.0 / 1000.0;
        let c = run(
            &ctx,
            Model::Wigner {
                imaginary_wavenumber: -1000.0,
            },
            1000.0,
        )
        .unwrap();
        assert!((c.reduced_frequency.unwrap() - u).abs() < 1e-8);
        assert!((c.kappa - (1.0 + u * u / 24.0)).abs() < 1e-9);
        assert!(c.warnings.is_empty());
        // The same mode at 300 K: u = 4.8, past √(24/7) = 1.85, below 2π.
        let cold = run(
            &ctx,
            Model::Wigner {
                imaginary_wavenumber: -1000.0,
            },
            300.0,
        )
        .unwrap();
        assert_eq!(cold.warnings.len(), 1);
        assert_eq!(cold.warnings[0].code, "TUNNEL_WIGNER_RANGE");
        let colder = run(
            &ctx,
            Model::Wigner {
                imaginary_wavenumber: -1000.0,
            },
            200.0,
        )
        .unwrap();
        assert_eq!(colder.warnings.len(), 2);
        assert_eq!(colder.warnings[1].code, "TUNNEL_BELOW_CROSSOVER");
    }

    #[test]
    fn no_model_is_exactly_one() {
        let c = run(&Ctx::new(), Model::None, 298.15).unwrap();
        assert_eq!(c.kappa.to_bits(), 1.0_f64.to_bits());
        assert!(c.reduced_frequency.is_none() && c.warnings.is_empty());
    }

    #[test]
    fn a_real_frequency_or_a_missing_barrier_is_refused() {
        let ctx = Ctx::new();
        for wavenumber in [1000.0, 0.0, f64::NAN, f64::NEG_INFINITY] {
            let refusal = run(
                &ctx,
                Model::Wigner {
                    imaginary_wavenumber: wavenumber,
                },
                300.0,
            );
            assert!(matches!(refusal, Err(QError::InvalidInput { .. })));
        }
        let eckart = |forward, reverse| Model::Eckart {
            imaginary_wavenumber: -1200.0,
            forward_barrier: forward,
            reverse_barrier: reverse,
        };
        assert!(run(&ctx, eckart(0.0, 10.0 * KCAL), 300.0).is_err());
        assert!(run(&ctx, eckart(10.0 * KCAL, -KCAL), 300.0).is_err());
        assert!(run(&ctx, eckart(10.0 * KCAL, 10.0 * KCAL), 0.0).is_err());
        assert!(run(&ctx, Model::None, f64::NAN).is_err());
        assert!(eckart_transmission(f64::NAN, -1200.0, 0.01, 0.01).is_err());
        ctx.cancel_token().cancel();
        assert!(matches!(
            run(&ctx, eckart(10.0 * KCAL, 12.0 * KCAL), 300.0),
            Err(QError::Cancelled { .. })
        ));
    }

    #[test]
    fn forward_and_reverse_share_one_transmission_coefficient_to_the_bit() {
        let ctx = Ctx::new();
        let eckart = |forward, reverse| Model::Eckart {
            imaginary_wavenumber: -1500.0,
            forward_barrier: forward,
            reverse_barrier: reverse,
        };
        for temperature in [200.0, 298.15, 1000.0] {
            let forward = run(&ctx, eckart(9.7 * KCAL, 23.4 * KCAL), temperature).unwrap();
            let reverse = run(&ctx, eckart(23.4 * KCAL, 9.7 * KCAL), temperature).unwrap();
            assert_eq!(forward.kappa.to_bits(), reverse.kappa.to_bits());
            assert!(forward.kappa > 1.0);
            assert!(forward.quadrature_error < 1e-11 * forward.kappa);
        }
    }
}
