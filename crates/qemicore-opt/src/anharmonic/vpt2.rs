//! Second-order vibrational perturbation theory on a quartic force field.
//!
//! # What is computed
//!
//! With the harmonic oscillators as zeroth order, the cubic potential taken to
//! second order and the quartic to first, a vibrational level is
//!
//! ```text
//! G(n) = G₀ + Σ_i ω_i (n_i + ½) + Σ_{i≤j} x_ij (n_i + ½)(n_j + ½)
//! ```
//!
//! and the anharmonic constants are closed forms in the force constants,
//! written here in partial fractions so that every resonance denominator is a
//! separate, nameable term:
//!
//! ```text
//! x_ii = φ_iiii/16 − (1/16) Σ_k φ_iik² [ 2/ω_k + ½/(2ω_i+ω_k) − ½/(2ω_i−ω_k) ]
//!
//! x_ij = φ_iijj/4 − ¼ Σ_k φ_iik φ_jjk / ω_k
//!        − ⅛ Σ_k φ_ijk² [ 1/(ω_i+ω_j+ω_k) − 1/(ω_i+ω_j−ω_k)
//!                         + 1/(ω_i−ω_j+ω_k) + 1/(−ω_i+ω_j+ω_k) ]
//! ```
//!
//! A fundamental is `ν_i = ω_i + 2x_ii + ½ Σ_{j≠i} x_ij`. The zero-point
//! energy is not taken from a closed form for `G₀`; it is the second-order
//! energy of the vibrationless state written out as its (finite) sum over the
//! states the cubic potential reaches:
//!
//! ```text
//! E₀ = ½ Σ ω_i + (1/32) Σ_ij φ_iijj − (1/32) Σ_k (Σ_i φ_iik)²/ω_k
//!      − (1/144) Σ_k φ_kkk²/ω_k − (1/16) Σ_{i≠k} φ_iik²/(2ω_i+ω_k)
//!      − ⅛ Σ_{i<j<k} φ_ijk²/(ω_i+ω_j+ω_k)
//! ```
//!
//! Every denominator there is a sum of frequencies, so the zero-point energy
//! has no resonances at this order.
//!
//! **Only the potential contributes.** The Coriolis term
//! `Σ_α B_α (ζ_ij^α)² (ω_i/ω_j + ω_j/ω_i)` of the full `x_ij`, and the
//! corresponding pieces of `G₀`, come from the vibrational angular momentum
//! operator that this family omits throughout; the result says so
//! ([`Vpt2::omitted`]). That keeps VPT2 and [`super::vci`] descriptions of the
//! *same* Hamiltonian, which is what makes comparing them a check.
//!
//! # Fermi resonances are detected and reported, never repaired
//!
//! When `2ω_i ≈ ω_k` or `ω_i + ω_j ≈ ω_k` one denominator above is small and
//! the perturbation series is not converging for the states involved. The
//! detector uses the comparison Martin, Lee, Taylor and François proposed: for
//! the two coupled states alone, the exact splitting differs from its
//! second-order expansion by `W⁴/Δ³` at leading order, where `Δ` is the
//! detuning and `W` the coupling matrix element — `φ_iik/4` for an overtone,
//! `φ_ijk/(2√2)` for a combination. A denominator whose `|W⁴/Δ³|` exceeds
//! [`Settings::resonance_threshold`] is listed in [`Vpt2::resonances`] and the
//! modes it touches are flagged in [`Vpt2::resonant`].
//!
//! The constants and fundamentals are still the plain second-order values —
//! *with* the resonant term in them. No deperturbation is applied here:
//! removing a term and diagonalizing a model block is a different method
//! (GVPT2) whose answer depends on the threshold, and it is
//! [`super::gvpt2`]. A flagged fundamental is therefore a number to distrust
//! here, and [`super::gvpt2`] or [`super::vci`] is the method to read it
//! from. A denominator that is exactly zero makes the constants undefined and
//! is refused.
//!
//! Exactly degenerate modes are refused by name: the term formula for a
//! symmetric or spherical top needs the vibrational angular momentum
//! constants `g_tt'`, which are not computed.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_tensor::dense::Matrix;

use super::force_field::QuarticForceField;
use super::{OmittedTerm, invalid, numeric, unsupported};

/// Default resonance threshold on `|W⁴/Δ³|`, in cm⁻¹.
///
/// One wavenumber: the size at which the second-order treatment of the pair
/// is wrong by more than the method is otherwise good for.
pub const DEFAULT_RESONANCE_THRESHOLD: f64 = 1.0;

/// Relative frequency difference below which two modes count as degenerate.
pub const DEGENERACY_TOLERANCE: f64 = 1e-9;

/// Controls for [`run`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Smallest `|W⁴/Δ³|`, in cm⁻¹, reported as a Fermi resonance.
    pub resonance_threshold: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            resonance_threshold: DEFAULT_RESONANCE_THRESHOLD,
        }
    }
}

/// Which two states a small denominator couples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResonanceKind {
    /// `2ω_i ≈ ω_k`: the overtone of `i` with the fundamental of `k`.
    Overtone,
    /// `ω_i + ω_j ≈ ω_k`: the combination of `i` and `j` with the fundamental
    /// of `k`.
    Combination,
}

/// One detected Fermi resonance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Resonance {
    /// Overtone or combination.
    pub kind: ResonanceKind,
    /// `[i, j, k]` with `ω_i + ω_j ≈ ω_k`; `i == j` for an overtone.
    pub modes: [usize; 3],
    /// `ω_i + ω_j − ω_k`, in cm⁻¹.
    pub detuning: f64,
    /// The force constant `φ_ijk`, in cm⁻¹.
    pub force_constant: f64,
    /// `|W⁴/Δ³|`, in cm⁻¹: the leading error of treating this pair to second
    /// order.
    pub two_level_error: f64,
}

/// VPT2 constants and levels, in cm⁻¹.
#[derive(Debug, Clone, PartialEq)]
pub struct Vpt2 {
    /// Harmonic wavenumbers.
    pub harmonic: Vec<f64>,
    /// `x_ij`, symmetric, `x_ii` on the diagonal.
    pub anharmonic_constants: Matrix<f64>,
    /// `ν_i = ω_i + 2x_ii + ½ Σ_{j≠i} x_ij`.
    pub fundamentals: Vec<f64>,
    /// Second-order energy of the vibrationless state.
    pub zero_point_energy: f64,
    /// Small denominators, in order of first mode, then kind.
    pub resonances: Vec<Resonance>,
    /// Whether each mode takes part in a detected resonance. A flagged
    /// fundamental still contains the resonant term.
    pub resonant: Vec<bool>,
    /// What the Hamiltonian does not contain.
    pub omitted: Vec<OmittedTerm>,
}

impl Vpt2 {
    /// `G(n) − G(0)` for `quanta` per mode, from the constants.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] if `quanta` does not have
    /// one entry per mode.
    pub fn term_value(&self, quanta: &[usize]) -> Result<f64> {
        if quanta.len() != self.harmonic.len() {
            return Err(invalid(
                "vpt2.quanta",
                format!(
                    "expected {} quantum numbers, got {}",
                    self.harmonic.len(),
                    quanta.len()
                ),
            ));
        }
        let mut value = 0.0;
        for (i, ni) in quanta.iter().enumerate() {
            let ni = *ni as f64;
            value += self.harmonic[i] * ni + self.anharmonic_constants.get(i, i) * (ni * ni + ni);
            for (j, nj) in quanta.iter().enumerate().skip(i + 1) {
                let nj = *nj as f64;
                value += self.anharmonic_constants.get(i, j) * (ni * nj + 0.5 * (ni + nj));
            }
        }
        Ok(value)
    }
}

/// Anharmonic constants, fundamentals and zero-point energy of `field`.
///
/// # Errors
/// - [`qemicore_common::QError::InvalidInput`] for a non-positive or
///   non-finite resonance threshold.
/// - [`qemicore_common::QError::Unsupported`] for exactly degenerate modes.
/// - [`qemicore_common::QError::Numeric`] for a vanishing resonance
///   denominator with a non-zero coupling, or any non-finite constant.
/// - [`qemicore_common::QError::Cancelled`] from the context.
pub fn run(ctx: &Ctx, field: &QuarticForceField, settings: &Settings) -> Result<Vpt2> {
    ctx.check_cancelled()?;
    if !settings.resonance_threshold.is_finite() || settings.resonance_threshold <= 0.0 {
        return Err(invalid(
            "vpt2.resonance_threshold",
            "expected a positive finite threshold in cm⁻¹",
        ));
    }
    let w = field.harmonic();
    let m = field.modes();
    for i in 0..m {
        for j in (i + 1)..m {
            if (w[i] - w[j]).abs() <= DEGENERACY_TOLERANCE * w[i].max(w[j]) {
                return Err(unsupported(
                    format!("VPT2 with degenerate modes {i} and {j} ({:.4} cm⁻¹)", w[i]),
                    "symmetric- and spherical-top term formulas need the vibrational angular \
                     momentum constants g_tt', which are not computed; use VCI",
                ));
            }
        }
    }

    let resonances = detect(field, settings.resonance_threshold)?;
    let mut resonant = vec![false; m];
    for resonance in &resonances {
        for mode in resonance.modes {
            resonant[mode] = true;
        }
    }

    let mut x = Matrix::zeros(m, m);
    for i in 0..m {
        ctx.check_cancelled()?;
        let mut diagonal = field.quartic(i, i, i, i) / 16.0;
        for k in 0..m {
            let phi = field.cubic(i, i, k);
            if phi == 0.0 {
                continue;
            }
            let bracket = 2.0 / w[k] + 0.5 / (2.0 * w[i] + w[k]) - 0.5 / (2.0 * w[i] - w[k]);
            diagonal -= phi * phi * bracket / 16.0;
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
                let bracket = 1.0 / (w[i] + w[j] + w[k]) - 1.0 / (w[i] + w[j] - w[k])
                    + 1.0 / (w[i] - w[j] + w[k])
                    + 1.0 / (w[j] - w[i] + w[k]);
                value -= phi * phi * bracket / 8.0;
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
    let zero_point_energy = zero_point(field);
    if !x.all_finite()
        || fundamentals.iter().any(|v| !v.is_finite())
        || !zero_point_energy.is_finite()
    {
        return Err(numeric(
            "vpt2",
            "non-finite anharmonic constant: a resonance denominator vanishes",
        ));
    }

    let mut omitted = vec![
        OmittedTerm::BeyondQuartic,
        OmittedTerm::VibrationalAngularMomentum,
        OmittedTerm::WatsonPseudopotential,
    ];
    omitted.sort_unstable();
    Ok(Vpt2 {
        harmonic: w.to_vec(),
        anharmonic_constants: x,
        fundamentals,
        zero_point_energy,
        resonances,
        resonant,
        omitted,
    })
}

/// Every denominator `ω_i + ω_j − ω_k` whose two-level error passes the
/// threshold.
fn detect(field: &QuarticForceField, threshold: f64) -> Result<Vec<Resonance>> {
    let w = field.harmonic();
    let m = field.modes();
    let mut found = Vec::new();
    for i in 0..m {
        for j in i..m {
            for k in 0..m {
                if k == i || k == j {
                    continue;
                }
                let phi = field.cubic(i, j, k);
                if phi == 0.0 {
                    continue;
                }
                let detuning = w[i] + w[j] - w[k];
                // W = φ/4 for an overtone, φ/(2√2) for a combination.
                let (kind, coupling4) = if i == j {
                    (ResonanceKind::Overtone, phi.powi(4) / 256.0)
                } else {
                    (ResonanceKind::Combination, phi.powi(4) / 64.0)
                };
                if detuning == 0.0 {
                    return Err(numeric(
                        "vpt2",
                        format!(
                            "modes {i}, {j} and {k} are in exact Fermi resonance \
                             (ω_i + ω_j = ω_k with φ = {phi:.4} cm⁻¹): the second-order \
                             constants are undefined; use VCI"
                        ),
                    ));
                }
                let two_level_error = (coupling4 / detuning.powi(3)).abs();
                if two_level_error >= threshold {
                    found.push(Resonance {
                        kind,
                        modes: [i, j, k],
                        detuning,
                        force_constant: phi,
                        two_level_error,
                    });
                }
            }
        }
    }
    Ok(found)
}

/// The second-order energy of the vibrationless state, as its sum over states.
pub(super) fn zero_point(field: &QuarticForceField) -> f64 {
    let w = field.harmonic();
    let m = field.modes();
    let mut energy = 0.0;
    for wi in w {
        energy += 0.5 * wi;
    }
    for i in 0..m {
        for j in 0..m {
            energy += field.quartic(i, i, j, j) / 32.0;
        }
    }
    for k in 0..m {
        // |1_k⟩, reached through q_k³ and through q_i² q_k.
        let mut single = 0.0;
        for i in 0..m {
            single += field.cubic(i, i, k);
        }
        energy -= single * single / (32.0 * w[k]);
        // |3_k⟩.
        energy -= field.cubic(k, k, k).powi(2) / (144.0 * w[k]);
        // |2_i 1_k⟩.
        for i in 0..m {
            if i != k {
                energy -= field.cubic(i, i, k).powi(2) / (16.0 * (2.0 * w[i] + w[k]));
            }
        }
    }
    // |1_i 1_j 1_k⟩.
    for i in 0..m {
        for j in (i + 1)..m {
            for k in (j + 1)..m {
                energy -= field.cubic(i, j, k).powi(2) / (8.0 * (w[i] + w[j] + w[k]));
            }
        }
    }
    energy
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stiff mode `k` coupled by `φ_iik`, `φ_jjk` and `φ_ijk` can be
    /// eliminated adiabatically: `q_k` follows the minimum of
    /// `½ω_k q_k² + F q_k`, leaving `−F²/2ω_k`. Averaging that over harmonic
    /// states gives `x_ii = −3φ_iik²/16ω_k`,
    /// `x_ij = −φ_iikφ_jjk/4ω_k − φ_ijk²/2ω_k` — the `ω_k → ∞` limit of the
    /// formulas, derived without them.
    #[test]
    fn the_stiff_mode_limit_is_adiabatic_elimination() {
        let stiff = 1.0e7;
        let (a, b, c) = (30.0, -50.0, 70.0);
        let field = QuarticForceField::new(
            &[900.0, 1400.0, stiff],
            &[([0, 0, 2], a), ([1, 1, 2], b), ([0, 1, 2], c)],
            &[],
        )
        .unwrap();
        let result = run(&Ctx::new(), &field, &Settings::default()).unwrap();
        let x = &result.anharmonic_constants;
        let scale = 1.0 / stiff;
        assert!((x.get(0, 0) / scale + 3.0 * a * a / 16.0).abs() < 1e-2);
        assert!((x.get(1, 1) / scale + 3.0 * b * b / 16.0).abs() < 1e-2);
        assert!((x.get(0, 1) / scale + a * b / 4.0 + c * c / 2.0).abs() < 1e-2);
        assert!(result.resonances.is_empty());
    }

    #[test]
    fn term_values_reproduce_the_fundamentals_and_reject_wrong_lengths() {
        let field = QuarticForceField::new(
            &[1000.0, 1700.0],
            &[([0, 0, 0], -120.0), ([0, 0, 1], 60.0), ([1, 1, 1], -200.0)],
            &[
                ([0, 0, 0, 0], 20.0),
                ([0, 0, 1, 1], -8.0),
                ([1, 1, 1, 1], 35.0),
            ],
        )
        .unwrap();
        let result = run(&Ctx::new(), &field, &Settings::default()).unwrap();
        for mode in 0..2 {
            let mut quanta = [0, 0];
            quanta[mode] = 1;
            let value = result.term_value(&quanta).unwrap();
            assert!((value - result.fundamentals[mode]).abs() < 1e-10);
        }
        assert!(result.term_value(&[0, 0]).unwrap().abs() < 1e-12);
        assert!(result.term_value(&[1]).is_err());
    }

    #[test]
    fn degenerate_modes_exact_resonances_and_bad_thresholds_are_refused() {
        let ctx = Ctx::new();
        let degenerate = QuarticForceField::new(&[1000.0, 1000.0], &[], &[]).unwrap();
        assert!(matches!(
            run(&ctx, &degenerate, &Settings::default()),
            Err(qemicore_common::QError::Unsupported { .. })
        ));
        let exact = QuarticForceField::new(&[1000.0, 2000.0], &[([0, 0, 1], 10.0)], &[]).unwrap();
        assert!(matches!(
            run(&ctx, &exact, &Settings::default()),
            Err(qemicore_common::QError::Numeric { .. })
        ));
        let fine = QuarticForceField::new(&[1000.0, 2100.0], &[], &[]).unwrap();
        for threshold in [0.0, -1.0, f64::NAN] {
            let settings = Settings {
                resonance_threshold: threshold,
            };
            assert!(run(&ctx, &fine, &settings).is_err());
        }
        ctx.cancel_token().cancel();
        assert!(run(&ctx, &fine, &Settings::default()).is_err());
    }
}
