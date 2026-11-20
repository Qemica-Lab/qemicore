//! Extrapolation of selected-CI energies to the limit of no perturbative
//! correction.
//!
//! As the selection threshold falls the variational space grows towards the
//! whole sector, the second-order correction `E_PT2` shrinks towards zero,
//! and `E_var + E_PT2` approaches the full-CI energy. Over the last part of
//! that approach the total is close to linear in the correction, so a
//! straight line through a ladder of calculations, read off at
//! `E_PT2 = 0`, estimates the limit (Holmes, Umrigar and Sharma,
//! arXiv:1708.03456, doi:10.1063/1.4998614, section V):
//!
//! ```text
//! E_var(ε) + E_PT2(ε) ≈ E_∞ + b · E_PT2(ε)
//! ```
//!
//! This is a fit, not a bound. The line is the unweighted least-squares one
//! and what is returned beside the intercept is what lets a caller judge
//! it: the residual of every rung, their root mean square and largest
//! magnitude, and the distance extrapolated — the difference between the
//! intercept and the total of the rung with the smallest correction. With
//! two rungs the line passes through both and the residuals are zero by
//! construction: they say nothing then, and only the distance is left.
//!
//! The line is only as good as the linearity it assumes. On sectors of a
//! few hundred or thousand determinants, with thresholds coarse enough to
//! leave something out, the correction overshoots and `E_var + E_PT2`
//! crosses the full-CI energy along the ladder; the fit then averages that
//! out and its intercept, while several times closer to full CI than the
//! best variational energy, is no closer than the best rung's own
//! corrected energy (measured in `tests/sci_upgrades.rs`). The published
//! use is on spaces of millions of determinants.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

use super::{Options, SciResult, Settings, run_with};
use crate::active::ActiveHamiltonian;
use crate::casci::Sector;

/// Most rungs [`extrapolate`] accepts.
pub const MAX_RUNGS: usize = 64;

/// A straight-line extrapolation of `E_var + E_PT2` against `E_PT2`.
#[derive(Debug, Clone, PartialEq)]
pub struct Extrapolation {
    /// The intercept: the fitted total at `E_PT2 = 0`, in the units and
    /// with the constants (core energy, nuclear repulsion) of the rungs.
    pub energy: f64,
    /// The slope `b` of the total against the correction, dimensionless.
    pub slope: f64,
    /// Rungs fitted.
    pub points: usize,
    /// The corrections of the rungs, ascending — the most negative first.
    pub corrections: Vec<f64>,
    /// The residual of each rung, its total less the line's, in the order
    /// of [`Extrapolation::corrections`].
    pub residuals: Vec<f64>,
    /// Root mean square of the residuals over the rungs. Zero to rounding
    /// with two rungs, whatever the quality of the extrapolation.
    pub residual_rms: f64,
    /// Largest magnitude among the residuals.
    pub residual_max: f64,
    /// The intercept less the total of the rung whose correction is
    /// smallest in magnitude: how far the line was followed beyond the
    /// data.
    pub distance: f64,
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "corr.sci.extrapolation".into(),
        message,
    }
}

/// Fit `E_var + E_PT2` linearly in `E_PT2` and read the line at zero.
///
/// `rungs` lists `(E_var, E_PT2)` of each calculation of a ladder, in any
/// order; the fit does not depend on it. The energies are taken as given:
/// a statistical error on a correction is not propagated.
///
/// # Errors
/// [`QError::InvalidInput`] for fewer than two rungs or more than
/// [`MAX_RUNGS`], a value that is not finite, and rungs whose corrections
/// are all the same, through which no line is determined.
#[allow(
    clippy::cast_precision_loss,
    reason = "a rung count is at most MAX_RUNGS"
)]
pub fn extrapolate(rungs: &[(f64, f64)]) -> Result<Extrapolation> {
    if rungs.len() < 2 || rungs.len() > MAX_RUNGS {
        return Err(invalid(format!(
            "{} rungs; a line needs at least 2 and at most {MAX_RUNGS} are accepted",
            rungs.len()
        )));
    }
    if rungs
        .iter()
        .any(|(variational, correction)| !(variational.is_finite() && correction.is_finite()))
    {
        return Err(invalid("an energy of a rung is not finite".into()));
    }
    // By correction, then by energy, so the sums have one order.
    let mut points: Vec<(f64, f64)> = rungs
        .iter()
        .map(|&(variational, correction)| (correction, variational + correction))
        .collect();
    points.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let count = points.len() as f64;
    let (mut mean_x, mut mean_y) = (0.0, 0.0);
    for &(x, y) in &points {
        mean_x += x;
        mean_y += y;
    }
    mean_x /= count;
    mean_y /= count;
    let (mut spread, mut covariance) = (0.0, 0.0);
    let mut largest = 0.0_f64;
    for &(x, y) in &points {
        spread += (x - mean_x) * (x - mean_x);
        covariance += (x - mean_x) * (y - mean_y);
        largest = largest.max(x.abs());
    }
    // Corrections that agree to rounding determine no slope.
    if spread <= count * (1e-12 * largest) * (1e-12 * largest) {
        return Err(invalid(
            "the rungs have one and the same second-order correction: no line is determined; \
             a ladder needs different selection thresholds"
                .into(),
        ));
    }
    let slope = covariance / spread;
    let energy = mean_y - slope * mean_x;
    let residuals: Vec<f64> = points
        .iter()
        .map(|&(x, y)| y - (energy + slope * x))
        .collect();
    let mut squares = 0.0;
    let mut residual_max = 0.0_f64;
    for value in &residuals {
        squares += value * value;
        residual_max = residual_max.max(value.abs());
    }
    let mut nearest = points[0];
    for &point in &points {
        if point.0.abs() < nearest.0.abs() {
            nearest = point;
        }
    }
    if !(energy.is_finite() && slope.is_finite()) {
        return Err(QError::Numeric {
            operation: "sci/extrapolate".into(),
            message: "the fitted line is not finite".into(),
        });
    }
    Ok(Extrapolation {
        energy,
        slope,
        points: points.len(),
        corrections: points.iter().map(|point| point.0).collect(),
        residuals,
        residual_rms: (squares / count).sqrt(),
        residual_max,
        distance: energy - nearest.1,
    })
}

/// A ladder of selected-CI calculations and the extrapolation through it.
#[derive(Debug, Clone)]
pub struct Ladder {
    /// The selection thresholds, as given.
    pub thresholds: Vec<f64>,
    /// The calculation at each, in the same order.
    pub rungs: Vec<SciResult>,
    /// The line through their `(E_var, E_PT2)`.
    pub extrapolation: Extrapolation,
}

/// Run [`run_with`] at each selection threshold of `thresholds` — every
/// other setting as in `settings` — and extrapolate `E_var + E_PT2` to
/// `E_PT2 = 0`.
///
/// Each rung is an independent calculation from `start`; the energies
/// carry the core energy of `h` as [`SciResult`] does.
///
/// # Errors
/// [`QError::InvalidInput`] as [`extrapolate`] for the number of rungs, and
/// when the rungs do not differ in their correction — thresholds that all
/// select the whole sector, for one; [`QError::Unsupported`] with
/// [`Options::pt2_tail`], whose statistical error a least-squares line
/// through a few rungs would hide; and everything [`run_with`] returns.
pub fn extrapolated(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    sector: Sector,
    start: &[u64],
    settings: &Settings,
    options: &Options,
    thresholds: &[f64],
) -> Result<Ladder> {
    if thresholds.len() < 2 || thresholds.len() > MAX_RUNGS {
        return Err(invalid(format!(
            "{} thresholds; a line needs at least 2 and at most {MAX_RUNGS} are accepted",
            thresholds.len()
        )));
    }
    if options.pt2_tail.is_some() {
        return Err(QError::Unsupported {
            what: "extrapolating a ladder of sampled second-order energies: the statistical \
                   error of each rung would not be propagated to the limit"
                .into(),
            hint: Some("extrapolate deterministic corrections, batched if memory requires".into()),
        });
    }
    let mut rungs = Vec::with_capacity(thresholds.len());
    for &epsilon in thresholds {
        ctx.check_cancelled()?;
        rungs.push(run_with(
            ctx,
            h,
            sector,
            start,
            &Settings {
                epsilon_variational: epsilon,
                ..*settings
            },
            options,
        )?);
    }
    let pairs: Vec<(f64, f64)> = rungs
        .iter()
        .map(|rung| (rung.energy_variational, rung.energy_pt2))
        .collect();
    Ok(Ladder {
        thresholds: thresholds.to_vec(),
        extrapolation: extrapolate(&pairs)?,
        rungs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_is_recovered_and_a_bend_shows_in_the_residuals() {
        // Totals exactly on E = −1 + 0.25 x: any number of rungs, any order.
        let on_line = |x: f64| (-1.0 + 0.25 * x - x, x);
        let two = extrapolate(&[on_line(-0.02), on_line(-0.08)]).unwrap();
        assert!((two.energy + 1.0).abs() < 1e-14 && (two.slope - 0.25).abs() < 1e-12);
        assert!(two.residual_rms < 1e-15 && two.residual_max < 1e-15);
        // The nearest rung is x = −0.02, whose total is −1.005.
        assert!((two.distance - 0.005).abs() < 1e-14);
        assert_eq!(two.corrections, vec![-0.08, -0.02]);
        let four = [
            on_line(-0.01),
            on_line(-0.04),
            on_line(-0.02),
            on_line(-0.08),
        ];
        let fit = extrapolate(&four).unwrap();
        assert!((fit.energy + 1.0).abs() < 1e-14 && fit.residual_max < 1e-15);
        let mut reversed = four;
        reversed.reverse();
        let again = extrapolate(&reversed).unwrap();
        assert_eq!(again.energy.to_bits(), fit.energy.to_bits());
        assert_eq!(again.slope.to_bits(), fit.slope.to_bits());

        // Three rungs at x = −3, −2, −1 with totals 1, 0, 2: the
        // least-squares line is y = 2 + x/2, residuals ½, −1, ½.
        let bent = extrapolate(&[(4.0, -3.0), (2.0, -2.0), (3.0, -1.0)]).unwrap();
        assert!((bent.energy - 2.0).abs() < 1e-14 && (bent.slope - 0.5).abs() < 1e-14);
        for (residual, expected) in bent.residuals.iter().zip([0.5, -1.0, 0.5]) {
            assert!((residual - expected).abs() < 1e-14);
        }
        assert!((bent.residual_rms - 0.5_f64.sqrt()).abs() < 1e-14);
        assert!((bent.residual_max - 1.0).abs() < 1e-14);
        // Beyond the rung at x = −1, whose total is 2: no distance at all.
        assert!(bent.distance.abs() < 1e-14);
        assert_eq!(bent.points, 3);
    }

    #[test]
    fn what_determines_no_line_is_refused() {
        for bad in [
            &[][..],
            &[(-1.0, -0.1)][..],
            &[(-1.0, -0.1), (-1.1, -0.1)][..],
            &[(-1.0, 0.0), (-1.0, 0.0), (-1.0, 0.0)][..],
            &[(-1.0, -0.1), (f64::NAN, -0.2)][..],
            &[(-1.0, -0.1), (-1.0, f64::INFINITY)][..],
        ] {
            let error = extrapolate(bad).unwrap_err();
            assert_eq!(error.code(), "INVALID_INPUT", "{bad:?}");
        }
        let many = vec![(-1.0, -0.1); MAX_RUNGS + 1];
        assert!(extrapolate(&many).is_err());
    }
}
