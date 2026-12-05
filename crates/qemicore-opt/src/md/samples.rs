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
//!
//! # Where the equilibrated part starts
//!
//! By default the first [`DISCARD_FRACTION`] of the frames is dropped, a rule
//! of thumb that wastes a well-started run and under-discards a badly started
//! one. [`equilibration`] chooses the start instead (Chodera 2016): for a
//! candidate start `t₀` the rest of the series is worth
//! `N_eff(t₀) = (n − t₀) / s(t₀)` independent samples, `s` the statistical
//! inefficiency of that rest. An unequilibrated prefix inflates `s` — a
//! relaxation is a long correlation — so dropping it raises `N_eff`, and
//! past it every further frame dropped only lowers `n − t₀`. The start
//! taken is the candidate with the most effective samples. The candidates
//! are [`CANDIDATES`] evenly spaced starts in the first half of the series
//! and the default rule's own start, so the choice is never worth fewer
//! effective samples than the default's.
//!
//! What it does not do: a series that never reaches equilibrium has no
//! right answer and gets a start anyway; a relaxation slower than half the
//! run is outside the search; and with few frames left the blocking cannot
//! see a correlation longer than the blocks, the same limit the default has.

use qemicore_common::{QError, Result};

use super::{Frame, Trajectory};

/// Fewest blocks a level may have to count.
pub const MIN_BLOCKS: usize = 32;

/// Default fraction of frames discarded as equilibration.
pub const DISCARD_FRACTION: f64 = 0.2;

/// Candidate starts [`equilibration`] tries across the first half of a series.
pub const CANDIDATES: usize = 64;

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

/// The first entry of `series` from which it is worth the most independent
/// samples: the start of its equilibrated part (the module documentation says
/// how it is chosen, and what that does not cover). `fallback` is one more
/// candidate, the start another rule would take.
///
/// # Errors
/// [`QError::InvalidInput`] when no candidate leaves [`MIN_BLOCKS`] values,
/// or for a non-finite value.
pub fn equilibration(series: &[f64], fallback: usize) -> Result<usize> {
    let n = series.len();
    let stride = (n / 2).div_ceil(CANDIDATES).max(1);
    let mut starts: Vec<usize> = (0..=n / 2).step_by(stride).collect();
    starts.push(fallback.min(n));
    starts.sort_unstable();
    starts.dedup();
    let mut best: Option<(usize, f64)> = None;
    let mut refusal = None;
    for start in starts {
        match blocking(&series[start..]) {
            Ok(rest) => {
                let effective = rest.effective_samples();
                // The earliest start wins a tie: nothing is gained by
                // discarding more.
                if best.is_none_or(|(_, most)| effective > most) {
                    best = Some((start, effective));
                }
            }
            Err(error) => refusal = Some(error),
        }
    }
    match (best, refusal) {
        (Some((start, _)), _) => Ok(start),
        (None, Some(error)) => Err(error),
        (None, None) => Err(QError::InvalidInput {
            field: "md.samples".into(),
            message: "the series is empty".into(),
        }),
    }
}

/// How to draw samples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampleSettings {
    /// Fraction of frames discarded from the start, in `[0, 1)`.
    pub discard_fraction: f64,
    /// Choose the start with [`equilibration`] instead, the fraction's start
    /// being one of its candidates.
    pub automatic: bool,
}

impl Default for SampleSettings {
    fn default() -> Self {
        Self {
            discard_fraction: DISCARD_FRACTION,
            automatic: false,
        }
    }
}

/// Decorrelated frames and the statistics that spaced them.
#[derive(Debug, Clone)]
pub struct Samples {
    /// Frames one interval apart, after the discarded prefix.
    pub frames: Vec<Frame>,
    /// Stored frames discarded from the start as equilibration.
    pub discarded: usize,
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
    let mut start = ((fraction * total as f64).ceil() as usize).min(total);
    if settings.automatic {
        let whole: Vec<f64> = trajectory.frames.iter().map(|f| f.potential).collect();
        start = equilibration(&whole, start)?;
    }
    let kept = &trajectory.frames[start..];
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
        discarded: start,
        interval,
        correlation_time_fs: 0.5 * potential.inefficiency * frame_fs,
        potential,
    })
}
