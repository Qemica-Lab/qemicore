//! A broadened absorption spectrum from a stick spectrum, as plain data.
//!
//! Each state contributes a line of unit area centred on its excitation
//! energy and weighted by its oscillator strength, so the result is an
//! oscillator-strength density per electronvolt and its integral over all
//! energies is `Σ f`. The width is a full width at half maximum in eV and is
//! the caller's choice: it is a display parameter standing in for vibronic
//! structure, solvent and lifetime broadening that this engine does not
//! compute, not a property of the calculation.
//!
//! ```text
//! Gaussian    g(E) = (2/w) √(ln2/π) exp(−4 ln2 (E − E_n)² / w²)
//! Lorentzian  g(E) = (w / 2π) / ((E − E_n)² + w²/4)
//! ```

use qemicore_common::{QError, Result};

use super::State;

/// Most points a spectrum may be sampled at.
pub const MAX_POINTS: usize = 1 << 20;

/// How far below zero an oscillator strength may fall and still be read as a
/// dark line rounded through zero.
///
/// A response method whose strength is a product of two separately computed
/// moments — EOM-CCSD's `(2/3) ω Σ M⁰ⁿ Mⁿ⁰`, whose left and right moments are
/// not conjugates — puts a symmetry-forbidden line at `±` rounding, about
/// `1e-16 |M|²`; water's second EOM-CCSD singlet in STO-3G lands at
/// `-5.6e-33`. `1e-12` is four orders above that rounding and far below any
/// line a spectrum shows. A strength more negative than this is not rounding,
/// and is still refused.
pub const DARK_LINE_TOLERANCE: f64 = 1e-12;

/// The shape of each line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineShape {
    /// Unit-area Gaussian.
    Gaussian,
    /// Unit-area Lorentzian.
    Lorentzian,
}

/// How a stick spectrum is broadened and sampled.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Broadening {
    /// Line shape.
    pub shape: LineShape,
    /// Full width at half maximum, in electronvolts.
    pub fwhm_ev: f64,
    /// First sampled energy, in electronvolts.
    pub start_ev: f64,
    /// Last sampled energy, in electronvolts.
    pub end_ev: f64,
    /// Number of equally spaced samples, both ends included.
    pub points: usize,
}

/// A sampled spectrum.
#[derive(Debug, Clone, PartialEq)]
pub struct Spectrum {
    /// The settings it was made with.
    pub broadening: Broadening,
    /// Sample energies, in electronvolts, ascending.
    pub energies_ev: Vec<f64>,
    /// Oscillator-strength density at each sample, per electronvolt.
    pub intensity_per_ev: Vec<f64>,
}

/// One unit-area line of full width `fwhm` at a distance `offset` from its
/// centre, both in the same unit; the value is per that unit.
#[must_use]
pub fn line(shape: LineShape, fwhm: f64, offset: f64) -> f64 {
    match shape {
        LineShape::Gaussian => {
            let ln2 = std::f64::consts::LN_2;
            2.0 / fwhm
                * (ln2 / std::f64::consts::PI).sqrt()
                * (-4.0 * ln2 * offset * offset / (fwhm * fwhm)).exp()
        }
        LineShape::Lorentzian => {
            fwhm / (2.0 * std::f64::consts::PI) / (offset * offset + 0.25 * fwhm * fwhm)
        }
    }
}

/// Broaden the oscillator strengths of `states` onto an energy grid.
///
/// States of zero oscillator strength — every triplet — contribute nothing,
/// and so does one whose strength is negative by no more than
/// [`DARK_LINE_TOLERANCE`]: a dark line rounded through zero, drawn at zero
/// (the state itself keeps the value its method reported). A state at a
/// non-positive energy is refused, not drawn.
///
/// # Errors
/// Refuses a non-positive or nonfinite width, a nonfinite or empty energy
/// range, fewer than two or more than [`MAX_POINTS`] samples, and a state with
/// a nonfinite or non-positive energy or a nonfinite oscillator strength, or
/// one below `-DARK_LINE_TOLERANCE`.
pub fn broaden(states: &[State], broadening: Broadening) -> Result<Spectrum> {
    let invalid = |field: &str, message: &str| QError::InvalidInput {
        field: format!("tddft.spectrum.{field}"),
        message: message.into(),
    };
    if !broadening.fwhm_ev.is_finite() || broadening.fwhm_ev <= 0.0 {
        return Err(invalid(
            "fwhm_ev",
            "the full width at half maximum must be finite and positive",
        ));
    }
    if !broadening.start_ev.is_finite()
        || !broadening.end_ev.is_finite()
        || broadening.end_ev <= broadening.start_ev
    {
        return Err(invalid(
            "range",
            "a finite energy range with end above start is required",
        ));
    }
    if !(2..=MAX_POINTS).contains(&broadening.points) {
        return Err(invalid(
            "points",
            "between two and 2^20 sample points are required",
        ));
    }
    for state in states {
        if !state.energy.is_finite() || state.energy <= 0.0 {
            return Err(invalid(
                "states",
                "every state needs a finite positive excitation energy",
            ));
        }
        if !state.oscillator_strength.is_finite()
            || state.oscillator_strength < -DARK_LINE_TOLERANCE
        {
            return Err(invalid(
                "states",
                "every state needs a finite oscillator strength, non-negative to rounding",
            ));
        }
    }
    let step = (broadening.end_ev - broadening.start_ev) / (broadening.points - 1) as f64;
    let energies_ev: Vec<f64> = (0..broadening.points)
        .map(|index| broadening.start_ev + step * index as f64)
        .collect();
    let intensity_per_ev = energies_ev
        .iter()
        .map(|&energy| {
            let mut total = 0.0;
            for state in states {
                // A dark line rounded below zero is drawn at zero; every
                // other strength is used as it is, to the bit.
                let strength = if state.oscillator_strength < 0.0 {
                    0.0
                } else {
                    state.oscillator_strength
                };
                total += strength
                    * line(
                        broadening.shape,
                        broadening.fwhm_ev,
                        energy - state.energy_ev(),
                    );
            }
            total
        })
        .collect();
    Ok(Spectrum {
        broadening,
        energies_ev,
        intensity_per_ev,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stick(energy_ev: f64, strength: f64) -> State {
        State {
            energy: energy_ev * qemicore_common::units::HARTREE_PER_EV,
            residual: 0.0,
            x: vec![1.0],
            y: None,
            x_norm: 1.0,
            y_norm: 0.0,
            transition_dipole: [0.0; 3],
            oscillator_strength: strength,
            spin_forbidden: false,
            contributions: Vec::new(),
        }
    }

    fn settings(shape: LineShape) -> Broadening {
        Broadening {
            shape,
            fwhm_ev: 0.4,
            start_ev: 0.0,
            end_ev: 20.0,
            points: 20_001,
        }
    }

    fn area(spectrum: &Spectrum) -> f64 {
        // Trapezoid rule on the uniform grid.
        let step = spectrum.energies_ev[1] - spectrum.energies_ev[0];
        let inner: f64 = spectrum.intensity_per_ev[1..spectrum.intensity_per_ev.len() - 1]
            .iter()
            .sum();
        let ends = spectrum.intensity_per_ev[0] + spectrum.intensity_per_ev.last().expect("points");
        step * (inner + 0.5 * ends)
    }

    /// Closed forms: the peak heights `(2/w)√(ln2/π)` and `2/(πw)`, and half
    /// of each at half the width from the centre.
    #[test]
    fn each_line_has_its_closed_form_height_and_width() {
        let w = 0.4;
        let gaussian = 2.0 / w * (std::f64::consts::LN_2 / std::f64::consts::PI).sqrt();
        let lorentzian = 2.0 / (std::f64::consts::PI * w);
        for (shape, peak) in [
            (LineShape::Gaussian, gaussian),
            (LineShape::Lorentzian, lorentzian),
        ] {
            assert!((line(shape, w, 0.0) - peak).abs() < 1e-14);
            assert!((line(shape, w, 0.5 * w) - 0.5 * peak).abs() < 1e-14);
            assert!((line(shape, w, -0.5 * w) - 0.5 * peak).abs() < 1e-14);
        }
    }

    #[test]
    fn the_area_under_a_spectrum_is_the_summed_oscillator_strength() {
        let states = [stick(6.0, 0.25), stick(9.5, 0.6), stick(9.6, 0.0)];
        let gaussian = broaden(&states, settings(LineShape::Gaussian)).expect("spectrum");
        assert!((area(&gaussian) - 0.85).abs() < 1e-9, "{}", area(&gaussian));
        // A Lorentzian's tails leave the window: the missing area of a line
        // at E0 in [a, b] is 1 − [atan(2(b−E0)/w) − atan(2(a−E0)/w)]/π.
        let lorentzian = broaden(&states, settings(LineShape::Lorentzian)).expect("spectrum");
        let inside = |centre: f64| {
            ((2.0 * (20.0 - centre) / 0.4).atan() - (2.0 * (0.0 - centre) / 0.4).atan())
                / std::f64::consts::PI
        };
        let expected = 0.25 * inside(6.0) + 0.6 * inside(9.5);
        assert!(
            (area(&lorentzian) - expected).abs() < 1e-6,
            "{} vs {expected}",
            area(&lorentzian)
        );
        // The maximum sits on the strongest line.
        let (peak, _) = gaussian
            .intensity_per_ev
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .expect("points");
        assert!((gaussian.energies_ev[peak] - 9.5).abs() < 2e-3);
    }

    #[test]
    fn malformed_spectra_are_refused() {
        let states = [stick(6.0, 0.25)];
        let base = settings(LineShape::Gaussian);
        let refused = |states: &[State], broadening: Broadening| {
            matches!(
                broaden(states, broadening),
                Err(QError::InvalidInput { .. })
            )
        };
        assert!(refused(
            &states,
            Broadening {
                fwhm_ev: 0.0,
                ..base
            }
        ));
        assert!(refused(
            &states,
            Broadening {
                fwhm_ev: f64::NAN,
                ..base
            }
        ));
        assert!(refused(
            &states,
            Broadening {
                end_ev: -1.0,
                ..base
            }
        ));
        assert!(refused(&states, Broadening { points: 1, ..base }));
        assert!(refused(
            &states,
            Broadening {
                points: MAX_POINTS + 1,
                ..base
            }
        ));
        assert!(refused(&[stick(-0.1, 0.2)], base));
        assert!(refused(&[stick(5.0, -0.2)], base));
        assert!(refused(&[stick(5.0, -2.0 * DARK_LINE_TOLERANCE)], base));
        assert!(refused(&[stick(5.0, f64::NAN)], base));
    }

    /// **A dark line rounded through zero is drawn at zero.** A strength
    /// within [`DARK_LINE_TOLERANCE`] below zero adds nothing, so the
    /// spectrum is the one without that state, bit for bit.
    #[test]
    fn a_dark_line_rounded_below_zero_is_drawn_at_zero() {
        let base = settings(LineShape::Lorentzian);
        let bright = [stick(6.0, 0.25)];
        let with_dark = [stick(6.0, 0.25), stick(7.0, -5.6e-33)];
        let at_floor = [stick(6.0, 0.25), stick(7.0, -DARK_LINE_TOLERANCE)];
        let alone = broaden(&bright, base).expect("bright");
        for states in [&with_dark[..], &at_floor[..]] {
            let drawn = broaden(states, base).expect("a dark line is drawn");
            for (a, b) in drawn.intensity_per_ev.iter().zip(&alone.intensity_per_ev) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }
}
