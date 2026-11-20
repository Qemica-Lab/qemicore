//! Decorrelated configurations from a trajectory.
//!
//! Successive frames of a trajectory are correlated, and a learned model
//! trained on them sees one configuration many times under different names.
//! [`samples()`] keeps frames one statistical inefficiency apart, measured by
//! blocking the potential energy (Flyvbjerg and Petersen 1989): average
//! neighbouring pairs repeatedly, and the variance of the mean estimated at
//! each level rises until the blocks are longer than the correlation time.
//!
//! The estimate taken is the **largest** over the levels that still hold at
//! least [`MIN_BLOCKS`] blocks, not a plateau found by inspection: the largest
//! can only overstate the error and the spacing, which costs samples, while a
//! misplaced plateau understates both.

use qemicore_common::{QError, Result};

use super::{Frame, Trajectory};

/// Fewest blocks a level may have to count.
pub const MIN_BLOCKS: usize = 32;

/// Default fraction of frames discarded as equilibration.
pub const DISCARD_FRACTION: f64 = 0.2;

/// The blocking analysis of one series.
#[derive(Debug, Clone, PartialEq)]
pub struct Blocking {
    /// Values in the series.
    pub count: usize,
    /// Arithmetic mean.
    pub mean: f64,
    /// Sample variance, `n − 1` denominator.
    pub variance: f64,
    /// Standard error of the mean, from the largest blocked estimate.
    pub standard_error: f64,
    /// Statistical inefficiency `s ≥ 1`: series entries per independent
    /// sample, the blocked variance of the mean over the naive one.
    pub inefficiency: f64,
    /// `(block length, standard error)` at every level considered.
    pub levels: Vec<(usize, f64)>,
}

impl Blocking {
    /// Independent samples the series is worth, `n / s`.
    #[must_use]
    pub fn effective_samples(&self) -> f64 {
        self.count as f64 / self.inefficiency
    }
}

/// Blocking analysis of `series`.
///
/// # Errors
/// [`QError::InvalidInput`] for fewer than [`MIN_BLOCKS`] values or a
/// non-finite one.
pub fn blocking(series: &[f64]) -> Result<Blocking> {
    if series.len() < MIN_BLOCKS {
        return Err(QError::InvalidInput {
            field: "md.samples".into(),
            message: format!(
                "{} values are too few to estimate a correlation; at least {MIN_BLOCKS} are needed",
                series.len()
            ),
        });
    }
    if series.iter().any(|x| !x.is_finite()) {
        return Err(QError::InvalidInput {
            field: "md.samples".into(),
            message: "the series contains a non-finite value".into(),
        });
    }
    let n = series.len();
    let mean = series.iter().sum::<f64>() / n as f64;
    let variance = series.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
    let naive = variance / n as f64;

    let mut levels = Vec::new();
    let mut largest = naive;
    let mut data = series.to_vec();
    let mut length = 1;
    while data.len() >= MIN_BLOCKS {
        let m = data.len();
        let level_mean = data.iter().sum::<f64>() / m as f64;
        let estimate =
            data.iter().map(|x| (x - level_mean).powi(2)).sum::<f64>() / (m * (m - 1)) as f64;
        levels.push((length, estimate.sqrt()));
        largest = largest.max(estimate);
        data = data.chunks_exact(2).map(|p| 0.5 * (p[0] + p[1])).collect();
        length *= 2;
    }
    let inefficiency = if naive > 0.0 {
        (largest / naive).max(1.0)
    } else {
        1.0
    };
    Ok(Blocking {
        count: n,
        mean,
        variance,
        standard_error: largest.sqrt(),
        inefficiency,
        levels,
    })
}

/// How to draw samples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampleSettings {
    /// Fraction of frames discarded from the start, in `[0, 1)`.
    pub discard_fraction: f64,
}

impl Default for SampleSettings {
    fn default() -> Self {
        Self {
            discard_fraction: DISCARD_FRACTION,
        }
    }
}

/// Decorrelated frames and the statistics that spaced them.
#[derive(Debug, Clone)]
pub struct Samples {
    /// Frames one interval apart, after the discarded prefix.
    pub frames: Vec<Frame>,
    /// Spacing in stored frames, `⌈s⌉`.
    pub interval: usize,
    /// Integrated autocorrelation time of the potential energy, fs, in the
    /// convention `s = 2τ / Δt_frame`.
    pub correlation_time_fs: f64,
    /// Blocking analysis of the retained potential energies.
    pub potential: Blocking,
}

/// Decorrelated configurations for downstream training or averaging.
///
/// # Errors
/// [`QError::InvalidInput`] for a discard fraction outside `[0, 1)` or fewer
/// than [`MIN_BLOCKS`] frames after the discard.
pub fn samples(trajectory: &Trajectory, settings: &SampleSettings) -> Result<Samples> {
    let fraction = settings.discard_fraction;
    if !fraction.is_finite() || !(0.0..1.0).contains(&fraction) {
        return Err(QError::InvalidInput {
            field: "md.samples.discard_fraction".into(),
            message: "must be in [0, 1)".into(),
        });
    }
    let total = trajectory.frames.len();
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "fraction is in [0, 1), so the product is in [0, total)"
    )]
    let start = (fraction * total as f64).ceil() as usize;
    let kept = &trajectory.frames[start.min(total)..];
    let series: Vec<f64> = kept.iter().map(|f| f.potential).collect();
    let potential = blocking(&series)?;
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the inefficiency is at least one and at most the series length"
    )]
    let interval = (potential.inefficiency.ceil() as usize).max(1);
    let frame_fs = trajectory.dt_fs * trajectory.stride as f64;
    Ok(Samples {
        frames: kept.iter().step_by(interval).cloned().collect(),
        interval,
        correlation_time_fs: 0.5 * potential.inefficiency * frame_fs,
        potential,
    })
}
