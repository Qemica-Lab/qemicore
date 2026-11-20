//! Threshold-free second-order levels: degeneracy-corrected (DCPT2) and
//! hybrid degeneracy-corrected (HDCPT2) perturbation theory.
//!
//! # Why a threshold-free variant
//!
//! [`super::gvpt2`] and [`super::resonance`] decide which couplings are
//! resonant with thresholds, and the levels jump when a coupling crosses one.
//! A zero-point energy, a partition function or a thermochemical quantity
//! summed over levels wants a smooth answer instead, and the benchmark of
//! Yang, Mendolicchio, Barone and Bloino recommends the hybrid scheme for
//! exactly those energy-only uses — while warning that it can miss
//! anharmonic effects on individual modes by about 50 cm⁻¹, so it is not the
//! method to read single bands from.
//!
//! # The replacement
//!
//! Every second-order term of the anharmonic constants of [`super::vpt2`]
//! whose denominator `D = ω_a + ω_b − ω_c` can vanish is written `N/D`:
//!
//! - in `x_ii`, `N = φ_iik²/32` with `D = 2ω_i − ω_k`;
//! - in `x_ij`, `N = φ_ijk²/8` with `D = ω_i + ω_j − ω_k`, and
//!   `N = −φ_ijk²/8` with `D = ω_i − ω_j + ω_k` and with `D = −ω_i + ω_j + ω_k`.
//!
//! **DCPT2** (Kuhler, Truhlar and Isaacson) replaces each by the two-level
//! expression it is the expansion of,
//!
//! ```text
//! N/D  →  sgn(N) sgn(D) [ √(|N| + D²/4) − |D|/2 ]
//! ```
//!
//! which equals `N/D` to leading order for `|N| ≪ D²` and stays finite at
//! `D = 0`. This is the form Table 1 of Yang et al. (2021) gives for the
//! Fermi term `f_iij²/8(2ω_i − ω_j)`.
//!
//! **HDCPT2** (Bloino, Biczysko and Barone 2012) mixes the two,
//! `Λ·(N/D) + (1 − Λ)·DCPT2`, with the switch
//!
//! ```text
//! Λ = [ tanh( α (√(k² ε²) − β) ) + 1 ] / 2 ,   k² = |N|,  ε = |D|/2
//! ```
//!
//! as eq. (73) of Piccardo, Bloino and Barone (2015) writes it,
//! `√(|ρ|² Δ²/4)` with `|ρ|²` the numerator and `Δ` the denominator of the
//! two-level problem, and as Gaussian's manual prints it (`√(k² ε²)`, `ε` half
//! the frequency difference). The published defaults `α = 1`, `β = 5 × 10⁵`
//! hold for `ρ` and `Δ` in cm⁻¹, so `β` is in cm⁻² and `α` in cm². The switch
//! is a near-step at `√|N|·|D| = 2β = 10⁶ cm⁻²`: the plain term is kept only
//! when both numerator and denominator are large, the regime where the
//! two-level form, an expansion in `|N|/D²`, no longer reproduces it.
//!
//! Which terms pass depends on the molecule: on RHF/STO-3G water and
//! formaldehyde the largest products are 1.26 × 10⁶ and 8.45 × 10⁵ cm⁻²,
//! so 2 of 21 and 1 of 149 far-from-resonance terms keep their plain value
//! and the rest take the two-level one; Piccardo et al. found HDCPT2 equal
//! to DCPT2 for cyclopropane. Every replaced term is reported with its `Λ`.
//!
//! An earlier version of this module took the switch from the MathML of
//! Table 1 of Yang et al. (2021), `tanh(α√(|D| W²) − β)`, where `α` multiplies
//! the root alone and the root has units of cm^(−3/2); that form is not the
//! one of the 2015 paper or the manual.
//!
//! The zero-point energy is [`super::vpt2`]'s: its sum-over-states form has
//! only sums of frequencies in its denominators and needs no replacement.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_tensor::dense::Matrix;

use super::force_field::QuarticForceField;
use super::vpt2;
use super::{OmittedTerm, invalid, numeric, unsupported};

/// Default `α` of the HDCPT2 switch, cm² (Piccardo et al. 2015; Gaussian).
pub const DEFAULT_ALPHA: f64 = 1.0;

/// Default `β` of the HDCPT2 switch, cm⁻² (Piccardo et al. 2015; Gaussian).
pub const DEFAULT_BETA: f64 = 5.0e5;

/// Which threshold-free scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Variant {
    /// Every resonance-prone term replaced by its two-level form.
    Dcpt2,
    /// The switched mixture of VPT2 and DCPT2 terms.
    Hdcpt2,
}

/// Controls for [`run`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// The scheme.
    pub variant: Variant,
    /// `α` of the switch, cm² (its steepness); used by [`Variant::Hdcpt2`]
    /// only.
    pub alpha: f64,
    /// `β` of the switch, cm⁻² (where `√|N|·|D|/2` turns it on); used by
    /// [`Variant::Hdcpt2`] only.
    pub beta: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            variant: Variant::Hdcpt2,
            alpha: DEFAULT_ALPHA,
            beta: DEFAULT_BETA,
        }
    }
}

/// One resonance-prone term and what replaced it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReplacedTerm {
    /// The constant `x_ij` it belongs to, `i ≤ j`.
    pub constant: [usize; 2],
    /// `[a, b, c]` of `D = ω_a + ω_b − ω_c`.
    pub denominator_modes: [usize; 3],
    /// `D`, cm⁻¹.
    pub denominator: f64,
    /// The plain second-order value `N/D`, cm⁻¹ (infinite at `D = 0`).
    pub vpt2: f64,
    /// The two-level value, cm⁻¹.
    pub dcpt2: f64,
    /// The switch `Λ` (1 under VPT2 weight, 0 under DCPT2); 0 for DCPT2.
    pub lambda: f64,
    /// The value used, cm⁻¹.
    pub used: f64,
}

/// Threshold-free second-order constants and levels, cm⁻¹.
#[derive(Debug, Clone, PartialEq)]
pub struct Hdcpt2 {
    /// Harmonic wavenumbers.
    pub harmonic: Vec<f64>,
    /// The scheme.
    pub variant: Variant,
    /// `x_ij` with every resonance-prone term replaced.
    pub anharmonic_constants: Matrix<f64>,
    /// `ν_i = ω_i + 2x_ii + ½ Σ_{j≠i} x_ij`.
    pub fundamentals: Vec<f64>,
    /// Second-order zero-point energy, [`super::vpt2`]'s.
    pub zero_point_energy: f64,
    /// Every replaced term with a non-zero force constant.
    pub replaced: Vec<ReplacedTerm>,
    /// What the Hamiltonian does not contain.
    pub omitted: Vec<OmittedTerm>,
}

impl Hdcpt2 {
    /// `G(n) − G(0)` from the constants.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] for the wrong number of
    /// quanta.
    pub fn term_value(&self, quanta: &[usize]) -> Result<f64> {
        if quanta.len() != self.harmonic.len() {
            return Err(invalid(
                "hdcpt2.quanta",
                format!(
                    "expected {} quantum numbers, got {}",
                    self.harmonic.len(),
                    quanta.len()
                ),
            ));
        }
        let x = &self.anharmonic_constants;
        let mut value = 0.0;
        for (i, ni) in quanta.iter().enumerate() {
            let ni = *ni as f64;
            value += self.harmonic[i] * ni + x.get(i, i) * (ni * ni + ni);
            for (j, nj) in quanta.iter().enumerate().skip(i + 1) {
                let nj = *nj as f64;
                value += x.get(i, j) * (ni * nj + 0.5 * (ni + nj));
            }
        }
        Ok(value)
    }
}

/// The two-level replacement of `N/D`.
fn two_level(n: f64, d: f64) -> f64 {
    let magnitude = (n.abs() + 0.25 * d * d).sqrt() - 0.5 * d.abs();
    let sign = if (n >= 0.0) == (d >= 0.0) { 1.0 } else { -1.0 };
    sign * magnitude
}

/// The HDCPT2 weight of the plain term `N/D`:
/// `[tanh(α(√|N|·|D|/2 − β)) + 1]/2`, with `N` in cm⁻² and `D` in cm⁻¹.
fn switch(n: f64, d: f64, alpha: f64, beta: f64) -> f64 {
    0.5 * ((alpha * (n.abs().sqrt() * 0.5 * d.abs() - beta)).tanh() + 1.0)
}

/// Threshold-free constants, fundamentals and zero-point energy of `field`.
///
/// # Errors
/// - [`qemicore_common::QError::InvalidInput`] for a non-finite or negative
///   `α`, or a non-finite `β`.
/// - [`qemicore_common::QError::Unsupported`] for exactly degenerate modes.
/// - [`qemicore_common::QError::Numeric`] for a non-finite constant.
/// - [`qemicore_common::QError::Cancelled`] from the context.
#[allow(
    clippy::too_many_lines,
    reason = "one pass over the constants, written in the order of vpt2 so the two can be read side by side"
)]
pub fn run(ctx: &Ctx, field: &QuarticForceField, settings: &Settings) -> Result<Hdcpt2> {
    ctx.check_cancelled()?;
    if !settings.alpha.is_finite() || settings.alpha < 0.0 || !settings.beta.is_finite() {
        return Err(invalid(
            "hdcpt2.switch",
            "expected a non-negative finite alpha and a finite beta",
        ));
    }
    let w = field.harmonic();
    let m = field.modes();
    for i in 0..m {
        for j in (i + 1)..m {
            if (w[i] - w[j]).abs() <= vpt2::DEGENERACY_TOLERANCE * w[i].max(w[j]) {
                return Err(unsupported(
                    format!(
                        "HDCPT2 with degenerate modes {i} and {j} ({:.4} cm⁻¹)",
                        w[i]
                    ),
                    "symmetric- and spherical-top term formulas need the vibrational angular \
                     momentum constants g_tt', which are not computed; use VCI",
                ));
            }
        }
    }
    let mut replaced = Vec::new();
    let mut replace = |constant: [usize; 2], modes: [usize; 3], n: f64| -> f64 {
        let [a, b, c] = modes;
        let d = w[a] + w[b] - w[c];
        let dcpt2 = two_level(n, d);
        let plain = if d == 0.0 { f64::INFINITY } else { n / d };
        let lambda = match settings.variant {
            Variant::Dcpt2 => 0.0,
            Variant::Hdcpt2 => switch(n, d, settings.alpha, settings.beta),
        };
        let used = if d == 0.0 || lambda == 0.0 {
            dcpt2
        } else {
            lambda * plain + (1.0 - lambda) * dcpt2
        };
        replaced.push(ReplacedTerm {
            constant,
            denominator_modes: modes,
            denominator: d,
            vpt2: plain,
            dcpt2,
            lambda,
            used,
        });
        used
    };
    let mut x = Matrix::zeros(m, m);
    for i in 0..m {
        ctx.check_cancelled()?;
        let mut diagonal = field.quartic(i, i, i, i) / 16.0;
        for k in 0..m {
            let phi = field.cubic(i, i, k);
            if phi == 0.0 {
                continue;
            }
            diagonal -= phi * phi * (2.0 / w[k] + 0.5 / (2.0 * w[i] + w[k])) / 16.0;
            if k == i {
                // 2ω_i − ω_i = ω_i never vanishes: the plain term.
                diagonal += phi * phi / (32.0 * w[i]);
            } else {
                diagonal += replace([i, i], [i, i, k], phi * phi / 32.0);
            }
        }
        x.set(i, i, diagonal);
        for j in (i + 1)..m {
            let mut value = field.quartic(i, i, j, j) / 4.0;
            for k in 0..m {
                value -= field.cubic(i, i, k) * field.cubic(j, j, k) / (4.0 * w[k]);
                let phi = field.cubic(i, j, k);
                if phi == 0.0 {
                    continue;
                }
                let n = phi * phi / 8.0;
                value -= n / (w[i] + w[j] + w[k]);
                for (modes, sign) in [([i, j, k], 1.0), ([i, k, j], -1.0), ([j, k, i], -1.0)] {
                    let [a, b, c] = modes;
                    if c == a || c == b {
                        // ω_a + ω_b − ω_a = ω_b: a plain, never-resonant term.
                        value += sign * n / (w[a] + w[b] - w[c]);
                    } else {
                        value += replace([i, j], modes, sign * n);
                    }
                }
            }
            x.set(i, j, value);
            x.set(j, i, value);
        }
    }
    let fundamentals: Vec<f64> = (0..m)
        .map(|i| {
            let mut value = w[i] + 2.0 * x.get(i, i);
            for j in 0..m {
                if j != i {
                    value += 0.5 * x.get(i, j);
                }
            }
            value
        })
        .collect();
    let zero_point_energy = vpt2::zero_point(field);
    if !x.all_finite()
        || fundamentals.iter().any(|v| !v.is_finite())
        || !zero_point_energy.is_finite()
    {
        return Err(numeric("hdcpt2", "non-finite anharmonic constant"));
    }
    let mut omitted = vec![
        OmittedTerm::BeyondQuartic,
        OmittedTerm::VibrationalAngularMomentum,
        OmittedTerm::WatsonPseudopotential,
    ];
    omitted.sort_unstable();
    Ok(Hdcpt2 {
        harmonic: w.to_vec(),
        variant: settings.variant,
        anharmonic_constants: x,
        fundamentals,
        zero_point_energy,
        replaced,
        omitted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Far from resonance DCPT2 equals VPT2 to the order of `N²/D³`; at an
    /// exact resonance it is finite where VPT2 is refused.
    #[test]
    fn dcpt2_is_vpt2_far_from_resonance_and_finite_at_it() {
        let ctx = Ctx::new();
        let far = QuarticForceField::new(
            &[1000.0, 2600.0, 1450.0],
            &[([0, 0, 1], 30.0), ([0, 1, 2], 20.0), ([1, 1, 1], -90.0)],
            &[([0, 0, 0, 0], 20.0)],
        )
        .unwrap();
        let plain = vpt2::run(&ctx, &far, &vpt2::Settings::default()).unwrap();
        let dc = run(
            &ctx,
            &far,
            &Settings {
                variant: Variant::Dcpt2,
                ..Settings::default()
            },
        )
        .unwrap();
        for i in 0..3 {
            assert!(
                (plain.fundamentals[i] - dc.fundamentals[i]).abs() < 0.05,
                "{} {}",
                plain.fundamentals[i],
                dc.fundamentals[i]
            );
        }
        assert_eq!(
            dc.zero_point_energy.to_bits(),
            plain.zero_point_energy.to_bits()
        );
        let exact = QuarticForceField::new(&[1000.0, 2000.0], &[([0, 0, 1], 40.0)], &[]).unwrap();
        assert!(vpt2::run(&ctx, &exact, &vpt2::Settings::default()).is_err());
        let finite = run(&ctx, &exact, &Settings::default()).unwrap();
        assert!(finite.fundamentals.iter().all(|v| v.is_finite()));
        // At D = 0 the overtone term of x_00 is +√(φ²/32).
        let term = finite
            .replaced
            .iter()
            .find(|t| t.constant == [0, 0])
            .unwrap();
        assert!((term.used - (40.0_f64 * 40.0 / 32.0).sqrt()).abs() < 1e-12);
    }

    /// The switch keeps the plain term when numerator and denominator are
    /// both large and takes the two-level form near resonance; a softened
    /// switch lands the term between the two.
    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "tanh saturates to exactly ±1 and tanh(0) is exactly 0: the weights and the values they select are exact"
    )]
    fn the_switch_keeps_vpt2_far_from_resonance_and_dcpt2_at_it() {
        // The centre of the switch: √|N|·|D|/2 = β gives Λ = 1/2.
        assert_eq!(switch(1.0e6, 1000.0, DEFAULT_ALPHA, DEFAULT_BETA), 0.5);
        // A soft mode (200 cm⁻¹) with a large dimensionless cubic constant
        // coupled to a stiff one far from 2ω_0: N = φ²/32 = 5 × 10⁵ cm⁻²,
        // D = −1600 cm⁻¹, √|N|·|D|/2 ≈ 5.66 × 10⁵ > β. A third mode sits 1
        // cm⁻¹ off 2ω_0 with a weak coupling.
        let field = QuarticForceField::new(
            &[200.0, 2000.0, 401.0],
            &[([0, 0, 1], 4000.0), ([0, 0, 2], 50.0)],
            &[],
        )
        .unwrap();
        let ctx = Ctx::new();
        let hd = run(&ctx, &field, &Settings::default()).unwrap();
        let term = |k: usize| {
            *hd.replaced
                .iter()
                .find(|t| t.constant == [0, 0] && t.denominator_modes == [0, 0, k])
                .unwrap()
        };
        let far = term(1);
        assert_eq!(far.lambda, 1.0);
        assert_eq!(far.used, far.vpt2);
        // There the two-level form is 14 % off (−267.7 against −312.5 cm⁻¹):
        // |N|/D² = 0.2 is outside the expansion.
        assert!((far.dcpt2 - far.vpt2).abs() > 0.1 * far.vpt2.abs());
        let near = term(2);
        assert_eq!(near.lambda, 0.0);
        assert_eq!(near.used, near.dcpt2);
        // −78.1 cm⁻¹ from the plain term against +8.35 from the two-level one.
        assert!(near.vpt2.abs() > 5.0 * near.dcpt2.abs());

        // α = 10⁻⁵ cm² widens the step to ~10⁵ cm⁻²: the far term gets an
        // intermediate weight, and every term lies between its VPT2 and
        // DCPT2 values.
        let soft = Settings {
            alpha: 1.0e-5,
            ..Settings::default()
        };
        let mid = run(&ctx, &field, &soft).unwrap();
        let mid_far = mid
            .replaced
            .iter()
            .find(|t| t.constant == [0, 0] && t.denominator_modes == [0, 0, 1])
            .unwrap();
        assert!(
            mid_far.lambda > 0.5 && mid_far.lambda < 1.0,
            "{}",
            mid_far.lambda
        );
        for t in &mid.replaced {
            let (lo, hi) = (t.vpt2.min(t.dcpt2), t.vpt2.max(t.dcpt2));
            assert!(t.used > lo && t.used < hi, "{t:?}");
        }
    }

    #[test]
    fn the_two_level_form_has_the_signs_of_its_expansion() {
        for (n, d) in [(5.0, 100.0), (5.0, -100.0), (-5.0, 100.0), (-5.0, -100.0)] {
            let exact = two_level(n, d);
            assert!((exact - n / d).abs() < 1e-4, "{n} {d}: {exact}");
        }
    }
}
