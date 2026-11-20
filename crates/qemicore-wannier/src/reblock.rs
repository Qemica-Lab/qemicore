//! Reblocking of a correlated time series (Flyvbjerg and Petersen): the
//! statistical error bar of a Monte Carlo average.
//!
//! The series is averaged in pairs repeatedly; at level `k` it holds
//! `n_k = ⌊n/2^k⌋` block means, and the naive standard error of their mean,
//! `σ_k = √(Σ(x − x̄)² / (n_k (n_k − 1)))`, grows with `k` while blocks are
//! shorter than the correlation time and then levels off. Each `σ_k` carries
//! its own uncertainty `σ_k / √(2(n_k − 1))`.
//!
//! **The level reported** is the first level `k`, among those with at least
//! [`MIN_BLOCKS`] blocks, that no later such level exceeds by more than that
//! later level's own uncertainty. When that is the last level considered,
//! no plateau was seen: the error is reported from it and flagged
//! ([`Reblocked::plateau`] false), because the true error may be larger.
//! This criterion is this module's own choice, stated here, and not one taken
//! from the paper.

use serde::{Deserialize, Serialize};

/// Fewest blocks a level may have to be considered.
pub const MIN_BLOCKS: usize = 16;

/// One blocking level.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Level {
    /// Block length `2^k`.
    pub block: usize,
    /// Number of blocks.
    pub blocks: usize,
    /// Standard error of the mean at this level.
    pub error: f64,
    /// Uncertainty of that standard error.
    pub error_of_error: f64,
}

/// The reblocked mean of a series.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Reblocked {
    /// Mean of the series.
    pub mean: f64,
    /// Standard error at the chosen level.
    pub error: f64,
    /// Block length of the chosen level.
    pub block: usize,
    /// Whether a plateau was found; when false, `error` may underestimate.
    pub plateau: bool,
    /// Every level with at least [`MIN_BLOCKS`] blocks.
    pub levels: Vec<Level>,
}

/// Reblock `series`. `None` when it has fewer than [`MIN_BLOCKS`] points.
#[must_use]
pub fn reblock(series: &[f64]) -> Option<Reblocked> {
    if series.len() < MIN_BLOCKS {
        return None;
    }
    let n = series.len() as f64;
    let mean = series.iter().fold(0.0, |s, x| s + x) / n;
    let mut current = series.to_vec();
    let mut block = 1;
    let mut levels = Vec::new();
    while current.len() >= MIN_BLOCKS {
        let m = current.len() as f64;
        let local = current.iter().fold(0.0, |s, x| s + x) / m;
        let ss = current
            .iter()
            .fold(0.0, |s, x| s + (x - local) * (x - local));
        let error = (ss / (m * (m - 1.0))).sqrt();
        levels.push(Level {
            block,
            blocks: current.len(),
            error,
            error_of_error: error / (2.0 * (m - 1.0)).sqrt(),
        });
        current = current
            .chunks_exact(2)
            .map(|p| 0.5 * (p[0] + p[1]))
            .collect();
        block *= 2;
    }
    let chosen = (0..levels.len())
        .find(|&k| {
            levels[k + 1..]
                .iter()
                .all(|later| later.error <= levels[k].error + later.error_of_error)
        })
        .unwrap_or(levels.len() - 1);
    Some(Reblocked {
        mean,
        error: levels[chosen].error,
        block: levels[chosen].block,
        plateau: chosen + 1 < levels.len(),
        levels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uniform(state: &mut u64) -> f64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1_u64 << 53) as f64
    }

    #[test]
    fn independent_samples_give_the_textbook_standard_error() {
        // Uniform on [0, 1): σ² = 1/12, so the error of the mean of n is
        // 1/√(12 n).
        let mut state = 7;
        let series: Vec<f64> = (0..1 << 14).map(|_| uniform(&mut state)).collect();
        let r = reblock(&series).unwrap();
        let expected = 1.0 / (12.0 * series.len() as f64).sqrt();
        assert!((r.levels[0].error - expected).abs() < 0.03 * expected);
        assert!((r.error - expected).abs() < 0.15 * expected, "{r:?}");
    }

    #[test]
    fn correlated_samples_need_blocks_longer_than_the_correlation() {
        // AR(1), x_t = ρ x_{t−1} + ξ_t: the variance of the mean exceeds the
        // naive one by (1 + ρ)/(1 − ρ) for long series.
        let rho: f64 = 0.9;
        let mut state = 11;
        let mut x = 0.0;
        let series: Vec<f64> = (0..1 << 15)
            .map(|_| {
                x = rho * x + (uniform(&mut state) - 0.5);
                x
            })
            .collect();
        let r = reblock(&series).unwrap();
        let inflation = ((1.0 + rho) / (1.0 - rho)).sqrt();
        let ratio = r.error / r.levels[0].error;
        assert!(r.plateau);
        assert!(
            (ratio - inflation).abs() < 0.2 * inflation,
            "{ratio} vs {inflation}"
        );
        assert!(reblock(&series[..10]).is_none());
    }
}
