//! A seeded bootstrap: the spread of a statistic over resamplings of the
//! shots it was computed from.
//!
//! # Why it is here
//!
//! The estimators of this crate that are linear in the data carry a
//! standard error from the central limit theorem, and some carry a
//! theorem. A purified density matrix ([`crate::purification`]), a
//! postselected mean or a sample-based diagonalisation is none of these:
//! it is a nonlinear, usually biased function of the counts, and no
//! closed-form variance comes with it. The bootstrap gives such a
//! statistic an error statement from the data alone: the counts are
//! resampled with replacement, the statistic is recomputed on every
//! resampling, and the spread of the replicas stands in for the spread of
//! the statistic over repeated experiments.
//!
//! # The resampling
//!
//! The data are *strata*: one table of counted outcomes for each
//! independent measurement setting — a group of
//! [`crate::pauli_estimation`], a batch of samples. Settings are measured
//! independently with fixed shot numbers, so each stratum is resampled on
//! its own, keeping its number of shots: `n_g` draws with replacement from
//! the `n_g` recorded shots, a multinomial resampling of the table. Outcomes
//! that were never observed are never drawn.
//!
//! # What is reported
//!
//! For every component of the statistic: its value on the data as given,
//! the mean of the replicas, their standard deviation (the bootstrap
//! standard error), the difference between the replica mean and the value
//! (the bootstrap estimate of the bias) and the percentile interval at
//! the requested level — the `α/2` and `1 − α/2` quantiles of the
//! replicas. The interval is labelled [`Confidence::Estimate`]: it rests on
//! the resampling distribution resembling the sampling distribution,
//! which holds asymptotically for smooth statistics and is not a theorem
//! at any finite number of shots.
//!
//! Two intervals are returned. The *percentile* interval is the pair of
//! quantiles itself. The *basic* interval reflects them about the value,
//! `[2θ̂ − q_hi, 2θ̂ − q_lo]`: it takes the replicas' displacement from
//! the value as an estimate of the value's displacement from the truth,
//! and so corrects a bias to first order. For an unbiased, symmetric
//! statistic the two agree. They differ where it matters most here: a
//! statistic confined to one side of the truth. The purified energy of a
//! ground state is never below the lowest energy the conditions allow,
//! and neither is any replica of it, so a percentile interval lies
//! entirely on one side and need not contain the true energy at all (it
//! contained it in none of 300 experiments on H2). The basic interval
//! does better and still undercovers, because resampling a constrained
//! estimate reproduces only part of its bias. The bias estimate is
//! reported so that this can be seen; the method card gives the measured
//! coverages.
//!
//! # Determinism
//!
//! Replica `r` of stratum `g` draws from the stream
//! `derive_seed(derive_seed(seed, STREAM, r), STRATUM, g)`; replicas are
//! computed in parallel into an indexed buffer and folded serially. A run
//! is bitwise the same at every thread count, provided the statistic
//! itself is a function of its argument alone.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_sim::rng::SplitMix64;
use rayon::prelude::*;

use crate::measure;
use crate::stats::Confidence;

/// Fewest replicas a run accepts: below it a percentile is one of a
/// handful of values.
pub const MIN_REPLICAS: usize = 20;

/// Most replicas one run draws.
pub const MAX_REPLICAS: usize = 1 << 20;

/// Label of the stream the replica seeds are derived from.
const STREAM: u64 = 0x626f_6f74_7374_7270;

/// Label of the stream a replica's stratum seeds are derived from.
const STRATUM: u64 = 0x7374_7261_7475_6d00;

/// How to resample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// Number of resamplings.
    pub replicas: usize,
    /// Seed of the resampling streams; `None` takes the context's seed.
    pub seed: Option<u64>,
    /// The level of the percentile interval, in `(0, 1)`.
    pub level: f64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            replicas: 200,
            seed: None,
            level: 0.95,
        }
    }
}

/// The bootstrap summary of one component of a statistic.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Interval {
    /// The statistic on the data as given.
    pub value: f64,
    /// The mean of the replicas.
    pub mean: f64,
    /// The standard deviation of the replicas, divisor `R − 1`.
    pub standard_error: f64,
    /// `mean − value`: the bootstrap estimate of the statistic's bias.
    pub bias: f64,
    /// The `α/2` quantile of the replicas.
    pub lower: f64,
    /// The `1 − α/2` quantile of the replicas.
    pub upper: f64,
    /// The lower end of the basic interval, `2·value − upper`.
    pub basic_lower: f64,
    /// The upper end of the basic interval, `2·value − lower`.
    pub basic_upper: f64,
}

/// What a bootstrap returns.
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    /// One summary a component of the statistic.
    pub intervals: Vec<Interval>,
    /// Replicas drawn.
    pub replicas: usize,
    /// The level of the intervals.
    pub level: f64,
    /// What the intervals rest on: always [`Confidence::Estimate`].
    pub basis: Confidence,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: format!("bootstrap.{field}"),
        message,
    }
}

/// One resampling of a table of counts: as many draws as the table holds
/// shots, each one of the recorded shots with equal probability. Outcomes
/// keep their order; those drawn no times are left out.
///
/// # Errors
/// [`QError::InvalidInput`] for a table with no shots or a total beyond 64
/// bits.
pub fn resample<K: Copy>(table: &[(K, u64)], seed: u64) -> Result<Vec<(K, u64)>> {
    let mut cumulative = Vec::with_capacity(table.len());
    let mut total: u64 = 0;
    for &(_, count) in table {
        total = total
            .checked_add(count)
            .ok_or_else(|| invalid("strata", "a shot count beyond 64 bits".into()))?;
        cumulative.push(total);
    }
    if total == 0 {
        return Err(invalid(
            "strata",
            "a table with no shots cannot be resampled".into(),
        ));
    }
    let mut rng = SplitMix64::new(seed);
    let mut drawn = vec![0u64; table.len()];
    for _ in 0..total {
        let shot = measure::uniform_below(&mut rng, total);
        drawn[cumulative.partition_point(|&c| c <= shot)] += 1;
    }
    Ok(table
        .iter()
        .zip(drawn)
        .filter(|(_, count)| *count > 0)
        .map(|(&(outcome, _), count)| (outcome, count))
        .collect())
}

/// The entry of ascending `sorted` at quantile `q`: the order statistic of
/// rank `⌈q·R⌉`, at least the first and at most the last.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a rank is a non-negative fraction of a small count"
)]
fn quantile(sorted: &[f64], q: f64) -> f64 {
    let rank = (q * sorted.len() as f64).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

/// Bootstrap `statistic` over the strata `strata`.
///
/// `statistic` maps one table of counts a stratum, in the order given, to
/// a vector of numbers whose length does not depend on the counts. It is
/// called once on the data as given and once on every resampling, from
/// several threads.
///
/// # Errors
/// [`QError::InvalidInput`] for no strata, a stratum with no shots, fewer
/// than [`MIN_REPLICAS`] replicas, a level outside `(0, 1)`, a statistic
/// that returns no component, a nonfinite one or a different number of
/// them on a resampling; [`QError::Unsupported`] above [`MAX_REPLICAS`];
/// any error of the statistic, on the data or on a resampling — a replica
/// that cannot be computed is a refusal, not a dropped replica;
/// [`QError::Cancelled`].
pub fn run<K, F>(
    ctx: &Ctx,
    strata: &[Vec<(K, u64)>],
    options: &Options,
    statistic: F,
) -> Result<Output>
where
    K: Copy + Send + Sync,
    F: Fn(&[Vec<(K, u64)>]) -> Result<Vec<f64>> + Sync,
{
    ctx.check_cancelled()?;
    if strata.is_empty() {
        return Err(invalid("strata", "there is nothing to resample".into()));
    }
    check(options)?;
    let finite = |values: Vec<f64>, what: &str| -> Result<Vec<f64>> {
        if values.iter().all(|v| v.is_finite()) {
            Ok(values)
        } else {
            Err(invalid(
                "statistic",
                format!("the statistic is not finite on {what}"),
            ))
        }
    };
    let values = finite(statistic(strata)?, "the data")?;
    if values.is_empty() {
        return Err(invalid(
            "statistic",
            "the statistic has no component".into(),
        ));
    }
    let seed = options.seed.unwrap_or_else(|| ctx.seed());
    let replicas: Vec<Result<Vec<f64>>> = (0..options.replicas)
        .into_par_iter()
        .map(|r| {
            ctx.check_cancelled()?;
            let replica_seed = measure::derive_seed(seed, STREAM, r as u64);
            let resampled: Vec<Vec<(K, u64)>> = strata
                .iter()
                .enumerate()
                .map(|(g, table)| {
                    resample(table, measure::derive_seed(replica_seed, STRATUM, g as u64))
                })
                .collect::<Result<_>>()?;
            let out = finite(statistic(&resampled)?, "a resampling")?;
            if out.len() == values.len() {
                Ok(out)
            } else {
                Err(invalid(
                    "statistic",
                    format!(
                        "{} components on a resampling and {} on the data",
                        out.len(),
                        values.len()
                    ),
                ))
            }
        })
        .collect();
    let replicas: Vec<Vec<f64>> = replicas.into_iter().collect::<Result<_>>()?;
    Ok(Output {
        intervals: summarise(&values, &replicas, options.level),
        replicas: options.replicas,
        level: options.level,
        basis: Confidence::Estimate,
    })
}

fn check(options: &Options) -> Result<()> {
    if options.replicas < MIN_REPLICAS {
        return Err(invalid(
            "replicas",
            format!(
                "{} replicas; a percentile interval needs at least {MIN_REPLICAS}",
                options.replicas
            ),
        ));
    }
    if options.replicas > MAX_REPLICAS {
        return Err(QError::Unsupported {
            what: format!("{} bootstrap replicas", options.replicas),
            hint: Some(format!("one run draws at most {MAX_REPLICAS}")),
        });
    }
    if !(options.level > 0.0 && options.level < 1.0) {
        return Err(invalid(
            "level",
            format!("{} is not strictly between zero and one", options.level),
        ));
    }
    Ok(())
}

/// The summary of each component: the replicas folded in replica order.
fn summarise(values: &[f64], replicas: &[Vec<f64>], level: f64) -> Vec<Interval> {
    let count = replicas.len() as f64;
    let tail = 0.5 * (1.0 - level);
    values
        .iter()
        .enumerate()
        .map(|(c, &value)| {
            let mut column: Vec<f64> = replicas.iter().map(|r| r[c]).collect();
            let mean = column.iter().fold(0.0, |acc, v| acc + v) / count;
            let squares = column
                .iter()
                .fold(0.0, |acc, v| acc + (v - mean) * (v - mean));
            column.sort_by(f64::total_cmp);
            let (lower, upper) = (quantile(&column, tail), quantile(&column, 1.0 - tail));
            Interval {
                value,
                mean,
                standard_error: (squares / (count - 1.0)).sqrt(),
                bias: mean - value,
                lower,
                upper,
                basic_lower: 2.0f64.mul_add(value, -upper),
                basic_upper: 2.0f64.mul_add(value, -lower),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_resampling_keeps_the_shots_and_the_outcomes() {
        let table = vec![(7u64, 30u64), (9, 0), (11, 70)];
        let drawn = resample(&table, 5).unwrap();
        assert_eq!(drawn.iter().map(|&(_, c)| c).sum::<u64>(), 100);
        assert!(drawn.iter().all(|&(k, _)| k == 7 || k == 11));
        assert_eq!(drawn, resample(&table, 5).unwrap());
        assert_ne!(drawn, resample(&table, 6).unwrap());
        // Binomial(100, 0.3): mean 30, σ ≈ 4.6. Six σ.
        let low = drawn.iter().find(|&&(k, _)| k == 7).map_or(0, |&(_, c)| c);
        assert!((3..=58).contains(&low), "{low}");
        assert!(resample(&[(1u64, 0u64)], 1).is_err());
        assert!(resample::<u64>(&[], 1).is_err());
    }

    #[test]
    fn quantiles_are_order_statistics() {
        let sorted: Vec<f64> = (1..=40).map(f64::from).collect();
        assert!((quantile(&sorted, 0.025) - 1.0).abs() < f64::EPSILON);
        assert!((quantile(&sorted, 0.975) - 39.0).abs() < f64::EPSILON);
        assert!((quantile(&sorted, 0.5) - 20.0).abs() < f64::EPSILON);
        assert!((quantile(&sorted, 0.0) - 1.0).abs() < f64::EPSILON);
        assert!((quantile(&sorted, 1.0) - 40.0).abs() < f64::EPSILON);
    }
}
