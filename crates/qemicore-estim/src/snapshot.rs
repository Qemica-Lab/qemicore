//! The snapshot loop shared by the classical-shadow estimators.
//!
//! A classical shadow is a list of *snapshots*. Each draws a measurement
//! setting at random from an ensemble, prepares the state once, applies the
//! setting's basis change and reads every qubit. A Pauli string `P_k` that
//! the setting maps to `±Z_m` is *hit*, and contributes
//! `X_k = ±(1/p_k)(−1)^{|b ∧ m|}` to that snapshot, where `p_k` is the
//! probability that a random setting hits it; a string that is not hit
//! contributes zero. Then `E[X_k] = p_k · (1/p_k) · ⟨P_k⟩ = ⟨P_k⟩`: the
//! snapshot is an unbiased estimate of every string at once, and of every
//! observable by linearity. The ensembles differ only in which settings they
//! draw and what `1/p_k` is; that is the [`Ensemble`] trait.
//!
//! # Two estimators from the same snapshots
//!
//! The **empirical mean** over all `M` snapshots, with the standard error
//! from the unbiased sample variance of the per-snapshot values of the whole
//! observable (so correlations between its strings are included). And the
//! **median of means**: the snapshots are cut into `K` batches in the order
//! drawn, and the median of the `K` batch means is taken. The median of
//! means is the estimator the rigorous sample bound of [`crate::stats`]
//! describes; it trades a little variance for sub-Gaussian tails without a
//! boundedness assumption.
//!
//! # Determinism and cost
//!
//! The settings of all snapshots are drawn first from one stream. Snapshots
//! that drew the same setting are simulated together: the state is rotated
//! once and the outcomes drawn from a stream seeded by the setting's ordinal
//! among the distinct settings. That is the same distribution as rotating
//! once per snapshot — outcomes given a setting are independent — and it is
//! what makes ten thousand snapshots of a four-qubit state cost eighty-one
//! rotations. Distinct settings are processed in parallel into an indexed
//! buffer and folded serially in setting order.

use std::collections::BTreeMap;

use qemicore_common::ctx::{Ctx, MemoryBudget};
use qemicore_common::{QError, Result};
use qemicore_qir::circuit::Circuit;
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::statevector::Statevector;
use qemicore_tensor::workspace::Reservation;
use rayon::prelude::*;

use crate::measure;
use crate::observable::{Estimate, TermIndex};
use crate::stats::{self, Confidence, MedianOfMeans};

/// Stream label of the setting draws.
const DRAW_STREAM: u64 = 0x7365_7474_696e_6700;
/// Stream label of the outcome draws.
const SAMPLE_STREAM: u64 = 0x6f75_7463_6f6d_6500;

/// A string a setting measures, and what one outcome says about it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    /// Index of the string in the [`TermIndex`].
    pub string: usize,
    /// The diagonal mask `m`: the string reads `(−1)^{|b ∧ m|}` up to
    /// `value`.
    pub mask: u64,
    /// The sign of the diagonal image times the inverse hit probability.
    pub value: f64,
}

/// One measurement setting: a basis change and the strings it hits.
#[derive(Debug, Clone, PartialEq)]
pub struct Setting {
    /// The basis change; every qubit is read in `Z` after it.
    pub circuit: Circuit,
    /// The strings this setting measures.
    pub hits: Vec<Hit>,
}

/// A distribution over measurement settings.
pub trait Ensemble: Sync {
    /// What identifies a setting. Two snapshots with equal keys are
    /// simulated together.
    type Key: Ord + Clone + Send + Sync;

    /// Draw the setting of one snapshot.
    fn draw(&self, rng: &mut SplitMix64) -> Self::Key;

    /// Build the setting a key denotes.
    ///
    /// # Errors
    /// Whatever building the circuit refuses.
    fn setting(&self, key: &Self::Key) -> Result<Setting>;
}

/// How many snapshots, in how many batches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// Number of snapshots: state preparations.
    pub snapshots: usize,
    /// Number of batches of the median-of-means estimate.
    pub batches: usize,
    /// Seed; `None` takes the context's seed.
    pub seed: Option<u64>,
}

impl Options {
    /// `snapshots` snapshots in one batch, seeded from the context.
    #[must_use]
    pub const fn new(snapshots: usize) -> Self {
        Self {
            snapshots,
            batches: 1,
            seed: None,
        }
    }
}

/// What a shadow run returns.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// The empirical mean of each observable with its standard error.
    pub estimates: Vec<Estimate>,
    /// The median of the batch means of each observable. With one batch it
    /// equals the empirical mean.
    pub median_of_means: Vec<f64>,
    /// The unbiased sample variance of one snapshot of each observable.
    pub variances: Vec<f64>,
    /// Snapshots taken.
    pub snapshots: usize,
    /// Batches of the median of means.
    pub batches: usize,
    /// Distinct settings among the snapshots.
    pub settings: usize,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

/// The sums one setting contributes to one observable.
struct Contribution {
    observable: usize,
    sum: f64,
    squares: f64,
    batches: Vec<(usize, f64)>,
}

fn sample_setting<E: Ensemble>(
    ctx: &Ctx,
    state: &Statevector,
    index: &TermIndex,
    ensemble: &E,
    key: &E::Key,
    members: &[(usize, usize)],
    seed: u64,
) -> Result<Vec<Contribution>> {
    ctx.check_cancelled()?;
    let setting = ensemble.setting(key)?;
    let outcomes = measure::sample_after(ctx, state, &setting.circuit, members.len(), seed)?;
    let mut values: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for hit in &setting.hits {
        for &(observable, coefficient) in &index.users[hit.string] {
            let row = values
                .entry(observable as usize)
                .or_insert_with(|| vec![0.0; outcomes.len()]);
            let weight = coefficient * hit.value;
            for (slot, &outcome) in row.iter_mut().zip(&outcomes) {
                *slot += weight * measure::character(outcome, hit.mask);
            }
        }
    }
    Ok(values
        .into_iter()
        .map(|(observable, row)| {
            let mut contribution = Contribution {
                observable,
                sum: 0.0,
                squares: 0.0,
                batches: Vec::new(),
            };
            for (value, &(_, batch)) in row.iter().zip(members) {
                contribution.sum += value;
                contribution.squares += value * value;
                match contribution.batches.last_mut() {
                    Some((last, total)) if *last == batch => *total += value,
                    _ => contribution.batches.push((batch, *value)),
                }
            }
            contribution
        })
        .collect())
}

/// Take `options.snapshots` snapshots of `state` from `ensemble` and
/// estimate every observable of `index`.
///
/// # Errors
/// [`QError::InvalidInput`] for a state on the wrong register, fewer than two
/// snapshots, or a batch count that is zero or exceeds the snapshots;
/// [`QError::Unsupported`] above [`measure::MAX_QUBITS`] or
/// [`measure::MAX_SHOTS`]; [`QError::MemoryExceeded`]; [`QError::Cancelled`].
pub fn collect<E: Ensemble>(
    ctx: &Ctx,
    state: &Statevector,
    index: &TermIndex,
    ensemble: &E,
    options: &Options,
) -> Result<Report> {
    ctx.check_cancelled()?;
    measure::check_register(state, index.qubits)?;
    measure::check_shots(options.snapshots)?;
    let (snapshots, batches) = (options.snapshots, options.batches);
    if snapshots < 2 {
        return Err(invalid(
            "snapshots",
            "a standard error needs at least two snapshots".into(),
        ));
    }
    if batches == 0 || batches > snapshots {
        return Err(invalid(
            "batches",
            format!("{batches} batches cannot divide {snapshots} snapshots"),
        ));
    }
    let seed = options.seed.unwrap_or_else(|| ctx.seed());
    // The snapshot table: a setting key and two indices a snapshot.
    let _table = Reservation::new(ctx, 48 * snapshots as u64)?;

    let mut rng = SplitMix64::new(measure::derive_seed(seed, DRAW_STREAM, 0));
    let mut by_key: BTreeMap<E::Key, Vec<(usize, usize)>> = BTreeMap::new();
    let mut batch_sizes = vec![0usize; batches];
    for snapshot in 0..snapshots {
        if snapshot.is_multiple_of(4096) {
            ctx.check_cancelled()?;
        }
        let batch = usize::try_from(snapshot as u128 * batches as u128 / snapshots as u128)
            .map_err(|_| invalid("batches", "a batch index does not fit".into()))?;
        batch_sizes[batch] += 1;
        by_key
            .entry(ensemble.draw(&mut rng))
            .or_default()
            .push((snapshot, batch));
    }

    let settings: Vec<(&E::Key, &Vec<(usize, usize)>)> = by_key.iter().collect();
    let largest = settings.iter().map(|(_, m)| m.len()).max().unwrap_or(0);
    let concurrent = rayon::current_num_threads().min(settings.len()) as u64;
    let per_task = measure::copy_bytes(index.qubits)
        .saturating_add(measure::copy_bytes(index.qubits) / 2)
        .saturating_add(8 * largest as u64);
    let needed = concurrent.saturating_mul(per_task);
    if needed >= MemoryBudget::THRESHOLD {
        ctx.memory().check(needed)?;
    }
    let results: Vec<Result<Vec<Contribution>>> = settings
        .par_iter()
        .enumerate()
        .map(|(ordinal, (key, members))| {
            let seed = measure::derive_seed(seed, SAMPLE_STREAM, ordinal as u64);
            sample_setting(ctx, state, index, ensemble, key, members, seed)
        })
        .collect();

    let observables = index.constants.len();
    let mut sums = vec![0.0; observables];
    let mut squares = vec![0.0; observables];
    let mut batch_sums = vec![vec![0.0; observables]; batches];
    for result in results {
        for contribution in result? {
            sums[contribution.observable] += contribution.sum;
            squares[contribution.observable] += contribution.squares;
            for (batch, total) in contribution.batches {
                batch_sums[batch][contribution.observable] += total;
            }
        }
    }

    let m = snapshots as f64;
    let mut estimates = Vec::with_capacity(observables);
    let mut median_of_means = Vec::with_capacity(observables);
    let mut variances = Vec::with_capacity(observables);
    for o in 0..observables {
        let mean = sums[o] / m;
        let variance = ((squares[o] - sums[o] * mean) / (m - 1.0)).max(0.0);
        estimates.push(Estimate {
            value: index.constants[o] + mean,
            standard_error: (variance / m).sqrt(),
        });
        variances.push(variance);
        let mut means: Vec<f64> = batch_sums
            .iter()
            .zip(&batch_sizes)
            .map(|(row, size)| row[o] / *size as f64)
            .collect();
        median_of_means.push(index.constants[o] + stats::median(&mut means).unwrap_or(0.0));
    }
    Ok(Report {
        estimates,
        median_of_means,
        variances,
        snapshots,
        batches,
        settings: settings.len(),
    })
}

/// State-independent bounds on one snapshot of an observable.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SnapshotBound {
    /// An upper bound on the variance of one snapshot.
    pub variance: f64,
    /// An upper bound on `|X − E X|` for one snapshot.
    pub deviation: f64,
}

/// The a-priori cost of a precision target for a shadow estimator.
#[derive(Debug, Clone, PartialEq)]
pub struct Account {
    /// Number of observables: the `L` of the union bound.
    pub observables: usize,
    /// The largest single-snapshot variance bound among them.
    pub variance_bound: f64,
    /// The largest single-snapshot deviation bound among them.
    pub deviation_bound: f64,
    /// The median-of-means design that meets the target, a
    /// [`Confidence::Bound`] from Chebyshev and Hoeffding.
    pub median_of_means: MedianOfMeans,
    /// Total snapshots of that design.
    pub median_of_means_snapshots: u64,
    /// Snapshots for the empirical mean under Bernstein's inequality, a
    /// [`Confidence::Bound`].
    pub bernstein_snapshots: u64,
    /// The largest supplied variance, when variances were supplied.
    pub variance: Option<f64>,
    /// Snapshots for the empirical mean under the normal approximation with
    /// the supplied variances, a [`Confidence::Estimate`].
    pub clt_snapshots: Option<u64>,
}

impl Account {
    /// The smaller of the two rigorous counts, and its basis.
    #[must_use]
    pub fn bound(&self) -> (u64, Confidence) {
        (
            self.median_of_means_snapshots.min(self.bernstein_snapshots),
            Confidence::Bound,
        )
    }
}

/// The snapshots needed for every observable to be within `epsilon` with
/// probability `1 − failure_probability`, from per-observable bounds and,
/// optionally, measured or exact variances.
///
/// # Errors
/// As [`stats::check_target`]; [`QError::InvalidInput`] for a variance list
/// of the wrong length or with a negative or non-finite entry;
/// [`QError::Unsupported`] for a count beyond 64 bits.
pub fn account(
    bounds: &[SnapshotBound],
    epsilon: f64,
    failure_probability: f64,
    variances: Option<&[f64]>,
) -> Result<Account> {
    let observables = bounds.len();
    stats::check_target(epsilon, failure_probability, observables)?;
    let variance_bound = bounds.iter().fold(0.0, |acc: f64, b| acc.max(b.variance));
    let deviation_bound = bounds.iter().fold(0.0, |acc: f64, b| acc.max(b.deviation));
    let median_of_means =
        stats::median_of_means(variance_bound, epsilon, observables, failure_probability)?;
    let mut bernstein_snapshots = 1;
    for bound in bounds {
        bernstein_snapshots = bernstein_snapshots.max(stats::bernstein_shots(
            bound.variance,
            bound.deviation,
            epsilon,
            observables,
            failure_probability,
        )?);
    }
    let (variance, clt_snapshots) = match variances {
        None => (None, None),
        Some(values) => {
            if values.len() != observables {
                return Err(invalid(
                    "variances",
                    format!("{} variances for {observables} observables", values.len()),
                ));
            }
            if values.iter().any(|v| !(v.is_finite() && *v >= 0.0)) {
                return Err(invalid(
                    "variances",
                    "a variance is negative or not finite".into(),
                ));
            }
            let largest = values.iter().fold(0.0, |acc: f64, v| acc.max(*v));
            let count = stats::clt_shots(largest, epsilon, observables, failure_probability)?;
            (Some(largest), Some(count.max(2)))
        }
    };
    Ok(Account {
        observables,
        variance_bound,
        deviation_bound,
        median_of_means,
        median_of_means_snapshots: median_of_means.total()?,
        bernstein_snapshots: bernstein_snapshots.max(2),
        variance,
        clt_snapshots,
    })
}
