//! Grouped Pauli estimation of observables from sampled shots.
//!
//! # The estimator
//!
//! The distinct Pauli strings of the observables are partitioned into
//! simultaneously measurable groups ([`crate::grouping`]). Group `g` is
//! measured `n_g` times: the state is prepared, the group's basis change is
//! applied and every qubit is read. From one outcome `b` every string of the
//! group is read at once, so the part of observable `o` that lives in group
//! `g`,
//!
//! ```text
//! O_og = Σ_{k ∈ g} c_ok P_k,
//! ```
//!
//! has the single-shot value `v_og(b) = Σ_k c_ok s_k (−1)^{|b ∧ m_k|}`, with
//! `±Z_{m_k}` the image of `P_k` under the basis change. The estimate is the
//! constant plus the sum over groups of the sample means of `v_og`. It is
//! unbiased, because each sample mean is.
//!
//! # The error bar, and why covariance needs no special handling
//!
//! Shots of different groups are independent, so
//!
//! ```text
//! Var(Ô) = Σ_g σ_og² / n_g,     σ_og² = Var(v_og).
//! ```
//!
//! Strings of the same group are read from the same outcome and are
//! correlated. Evaluating `v_og` shot by shot and taking the sample variance
//! of *that* includes every covariance exactly; summing per-string variances
//! would not. The reported standard error is the square root of
//! `Σ_g s_og² / n_g` with `s_og²` the unbiased sample variance, which is why
//! every group needs at least [`MIN_GROUP_SHOTS`] shots.
//!
//! # Shot allocation
//!
//! With fractions `f_g` of the budget, `Var(Ô) = (1/N) Σ_g σ_og² / f_g`. By
//! Cauchy–Schwarz this is at least `(Σ_g σ_og)² / N`, with equality at
//! `f_g ∝ σ_og`. The variances are not known in advance; the half-range
//! `λ_og = Σ_{k∈g} |c_ok|` bounds `σ_og`, and [`Allocation::WeightProportional`]
//! takes `f_g ∝ max_o λ_og`. For a single observable that is the allocation
//! minimising the worst-case variance bound `Σ_g λ_g²/n_g`, which becomes
//! `λ²/N` with `λ = Σ_k |c_k|`. For several observables it is a heuristic
//! with the bound `Var(Ô_o) ≤ λ_o · Σ_g max_o' λ_o'g / N`.
//!
//! # Sample complexity, a priori
//!
//! [`sample_complexity`] answers "how many shots for every observable to be
//! within `ε` with probability `1 − δ`" two ways, labelled:
//!
//! - **Bound** (Hoeffding and a union bound over the `L` observables): one
//!   shot of group `g` changes `Ô_o` by at most `2λ_og/n_g`, so
//!   `Σ_g λ_og²/n_g ≤ ε² / (2 ln(2L/δ))` suffices. It needs only the
//!   coefficients, holds for every state and every `N`, and is loose.
//! - **Estimate** (central limit theorem, Bonferroni over the `L`
//!   observables): `N = z² · max_o Σ_g σ_og²/f_g / ε²` with `z` the two-sided
//!   normal quantile at `δ/L`. It needs variances — measured in a pilot run
//!   ([`Sample::variances`]) or computed from a known state
//!   ([`exact_variances`]) — and is approximate.
//!
//! For an energy `L = 1`; for a reduced density matrix `L` is the number of
//! measured components and `ε` bounds each of them, the max-norm.
//!
//! # Determinism
//!
//! Groups are sampled in parallel. Group `g` draws from the stream
//! `derive_seed(seed, STREAM, g)` and writes its own slot of an indexed
//! buffer, which is folded serially, so a run is bitwise the same at every
//! thread count.

use qemicore_common::ctx::{Ctx, MemoryBudget};
use qemicore_common::{QError, Result};
use qemicore_ops::PauliString;
use qemicore_sim::statevector::Statevector;
use rayon::prelude::*;

use crate::grouping::{self, Group};
use crate::measure;
use crate::observable::{Estimate, Observable, TermIndex};
use crate::stats::{self, Confidence};

/// Fewest shots a group may be given: the unbiased sample variance divides
/// by `n − 1`.
pub const MIN_GROUP_SHOTS: usize = 2;

/// Label of the stream the group seeds are derived from.
const STREAM: u64 = 0x6772_6f75_7065_6400;

/// How far explicit allocation fractions may sum from one.
pub const FRACTION_TOLERANCE: f64 = 1e-9;

/// How the shot budget is divided among the groups.
#[derive(Debug, Clone, PartialEq)]
pub enum Allocation {
    /// The same number of shots for every group.
    Uniform,
    /// `f_g ∝ max_o λ_og`: optimal for the worst-case variance bound of a
    /// single observable.
    WeightProportional,
    /// Explicit fractions, one per group, positive and summing to one.
    Fractions(Vec<f64>),
}

/// How to estimate.
#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    /// Total shots, each one preparation of the state.
    pub shots: usize,
    /// Division of the shots among groups.
    pub allocation: Allocation,
    /// Seed of the outcome streams; `None` takes the context's seed.
    pub seed: Option<u64>,
    /// How strings are grouped. Read by [`run`]; [`estimate`] uses the plan
    /// it is given.
    pub grouping: grouping::Options,
}

impl Options {
    /// `shots` shots, weight-proportional allocation, qubit-wise grouping
    /// and the context's seed.
    #[must_use]
    pub fn new(shots: usize) -> Self {
        Self {
            shots,
            allocation: Allocation::WeightProportional,
            seed: None,
            grouping: grouping::Options::default(),
        }
    }
}

/// The part of one observable measured by one group.
#[derive(Debug, Clone, PartialEq)]
pub struct Part {
    /// Index of the observable.
    pub observable: usize,
    /// `λ_og = Σ_{k∈g} |c_ok|`: a single shot's value lies within this of
    /// zero.
    pub half_range: f64,
    /// `(m_k, c_ok s_k)`: the diagonal mask and the signed coefficient.
    terms: Vec<(u64, f64)>,
}

impl Part {
    /// The value of this part on one outcome.
    fn value(&self, outcome: usize) -> f64 {
        self.terms.iter().fold(0.0, |acc, &(mask, coefficient)| {
            acc + coefficient * measure::character(outcome, mask)
        })
    }
}

/// A grouping and how each observable decomposes over it.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// Register size.
    pub qubits: usize,
    /// The groups and their circuits.
    pub grouping: grouping::Output,
    /// For each group, the observables it contributes to, in observable
    /// order.
    pub parts: Vec<Vec<Part>>,
    /// The constant term of each observable.
    pub constants: Vec<f64>,
}

impl Plan {
    /// Number of observables.
    #[must_use]
    pub fn observables(&self) -> usize {
        self.constants.len()
    }

    /// Number of groups: distinct measurement settings.
    #[must_use]
    pub fn groups(&self) -> usize {
        self.parts.len()
    }

    /// Observables that need any measurement at all.
    fn measured(&self) -> usize {
        let mut seen = vec![false; self.constants.len()];
        for part in self.parts.iter().flatten() {
            seen[part.observable] = true;
        }
        seen.iter().filter(|s| **s).count()
    }
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

/// Group the strings of `observables` and decompose each observable over
/// the groups.
///
/// # Errors
/// The refusals of [`TermIndex::new`] and [`grouping::run`].
pub fn plan(ctx: &Ctx, observables: &[Observable], options: &grouping::Options) -> Result<Plan> {
    let index = TermIndex::new(observables, grouping::MAX_TERMS)?;
    let terms: Vec<(PauliString, f64)> = index
        .strings
        .iter()
        .copied()
        .zip(index.weights.iter().copied())
        .collect();
    let grouping = grouping::run(ctx, index.qubits, &terms, options)?;
    let mut parts = Vec::with_capacity(grouping.groups.len());
    for group in &grouping.groups {
        ctx.check_cancelled()?;
        let mut by_observable: std::collections::BTreeMap<usize, Part> =
            std::collections::BTreeMap::new();
        for member in &group.members {
            let at = index
                .strings
                .binary_search(&member.string)
                .map_err(|_| QError::Internal {
                    location: "qemicore_estim::pauli_estimation::plan".into(),
                    message: "a grouped string is not in the index".into(),
                })?;
            for &(observable, coefficient) in &index.users[at] {
                let observable = observable as usize;
                let part = by_observable.entry(observable).or_insert_with(|| Part {
                    observable,
                    half_range: 0.0,
                    terms: Vec::new(),
                });
                part.half_range += coefficient.abs();
                part.terms
                    .push((member.image.mask, coefficient * member.image.sign()));
            }
        }
        parts.push(by_observable.into_values().collect());
    }
    Ok(Plan {
        qubits: index.qubits,
        grouping,
        parts,
        constants: index.constants,
    })
}

/// The fraction of the budget each group receives under `allocation`.
///
/// # Errors
/// [`QError::InvalidInput`] for explicit fractions of the wrong length, not
/// positive and finite, or summing further than [`FRACTION_TOLERANCE`] from
/// one — they are refused, not renormalised.
pub fn fractions(plan: &Plan, allocation: &Allocation) -> Result<Vec<f64>> {
    let groups = plan.groups();
    match allocation {
        Allocation::Uniform => Ok(vec![1.0 / groups as f64; groups]),
        Allocation::WeightProportional => {
            let weights: Vec<f64> = plan
                .parts
                .iter()
                .map(|parts| parts.iter().fold(0.0, |acc, p| p.half_range.max(acc)))
                .collect();
            let total = weights.iter().fold(0.0, |acc, w| acc + w);
            Ok(weights.iter().map(|w| w / total).collect())
        }
        Allocation::Fractions(values) => {
            if values.len() != groups {
                return Err(invalid(
                    "allocation.fractions",
                    format!("{} fractions for {groups} groups", values.len()),
                ));
            }
            if values.iter().any(|f| !(f.is_finite() && *f > 0.0)) {
                return Err(invalid(
                    "allocation.fractions",
                    "every group needs a positive, finite fraction of the shots".into(),
                ));
            }
            let total = values.iter().fold(0.0, |acc, f| acc + f);
            if (total - 1.0).abs() > FRACTION_TOLERANCE {
                return Err(invalid(
                    "allocation.fractions",
                    format!("the fractions sum to {total}, not one; they are not renormalised"),
                ));
            }
            Ok(values.clone())
        }
    }
}

/// Divide `shots` among the groups: the floor of each group's share, then
/// the remainder one shot at a time in descending order of fractional part,
/// ties to the lower group index.
///
/// # Errors
/// As [`fractions`], and [`QError::InvalidInput`] when a group would receive
/// fewer than [`MIN_GROUP_SHOTS`].
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a share is a non-negative fraction of a usize"
)]
pub fn allocate(plan: &Plan, shots: usize, allocation: &Allocation) -> Result<Vec<usize>> {
    if plan.groups() == 0 {
        return Err(invalid(
            "plan",
            "the plan has no groups: there is nothing to measure".into(),
        ));
    }
    let fractions = fractions(plan, allocation)?;
    let shares: Vec<f64> = fractions.iter().map(|f| f * shots as f64).collect();
    let mut out: Vec<usize> = shares
        .iter()
        .map(|s| (s.floor() as usize).min(shots))
        .collect();
    let mut order: Vec<usize> = (0..out.len()).collect();
    order.sort_by(|&a, &b| {
        let (ra, rb) = (shares[a] - shares[a].floor(), shares[b] - shares[b].floor());
        rb.total_cmp(&ra).then(a.cmp(&b))
    });
    let mut assigned: usize = out.iter().sum();
    let mut cursor = order.iter().cycle();
    while assigned < shots {
        if let Some(&g) = cursor.next() {
            out[g] += 1;
            assigned += 1;
        }
    }
    let mut reverse = order.iter().rev().cycle();
    while assigned > shots {
        if let Some(&g) = reverse.next()
            && out[g] > 0
        {
            out[g] -= 1;
            assigned -= 1;
        }
    }
    if let Some((g, n)) = out.iter().enumerate().find(|(_, n)| **n < MIN_GROUP_SHOTS) {
        return Err(invalid(
            "shots",
            format!(
                "{shots} shots over {} groups leave group {g} with {n}; every group needs at \
                 least {MIN_GROUP_SHOTS} for a variance estimate",
                out.len()
            ),
        ));
    }
    Ok(out)
}

/// A single-shot variance for every part of a [`Plan`], laid out as
/// [`Plan::parts`].
#[derive(Debug, Clone, PartialEq)]
pub struct GroupVariances {
    /// `values[g][i]` is the variance of `plan.parts[g][i]`.
    pub values: Vec<Vec<f64>>,
}

/// What one run of the estimator returns.
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    /// The estimate of each observable with its standard error.
    pub estimates: Vec<Estimate>,
    /// Shots spent on each group.
    pub shots: Vec<usize>,
    /// Total shots: the number of state preparations.
    pub total_shots: usize,
    /// The unbiased sample variance of one shot of each part.
    pub variances: GroupVariances,
    /// The estimate of each distinct Pauli string, in canonical order.
    pub strings: Vec<(PauliString, Estimate)>,
}

/// A plan and the sample drawn with it.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// The grouping and decomposition used.
    pub plan: Plan,
    /// The estimates.
    pub sample: Sample,
}

struct GroupResult {
    means: Vec<f64>,
    variances: Vec<f64>,
    strings: Vec<(PauliString, Estimate)>,
}

fn sample_group(
    ctx: &Ctx,
    state: &Statevector,
    group: &Group,
    parts: &[Part],
    shots: usize,
    seed: u64,
) -> Result<GroupResult> {
    ctx.check_cancelled()?;
    let outcomes = measure::sample_after(ctx, state, &group.circuit, shots, seed)?;
    let histogram = measure::histogram(outcomes);
    Ok(read_group(group, parts, &histogram, shots as f64))
}

/// The means, variances and string estimates of one group from its counted
/// outcomes: the arithmetic of [`estimate`], shared with [`read_histograms`].
fn read_group(group: &Group, parts: &[Part], histogram: &[(usize, u64)], n: f64) -> GroupResult {
    let mut means = Vec::with_capacity(parts.len());
    let mut variances = Vec::with_capacity(parts.len());
    for part in parts {
        let (mean, variance) = moments(histogram, n, |b| part.value(b));
        means.push(mean);
        variances.push(variance);
    }
    let strings = group
        .members
        .iter()
        .map(|member| {
            let mean = histogram.iter().fold(0.0, |acc, &(b, count)| {
                acc + count as f64 * measure::character(b, member.image.mask)
            }) * member.image.sign()
                / n;
            let variance = mean.mul_add(-mean, 1.0).max(0.0) / (n - 1.0);
            (
                member.string,
                Estimate {
                    value: mean,
                    standard_error: variance.sqrt(),
                },
            )
        })
        .collect();
    GroupResult {
        means,
        variances,
        strings,
    }
}

/// The sample mean of a per-shot value over a histogram of `shots` outcomes,
/// and the unbiased sample variance of one shot.
fn moments(histogram: &[(usize, u64)], shots: f64, value: impl Fn(usize) -> f64) -> (f64, f64) {
    let values: Vec<f64> = histogram.iter().map(|&(b, _)| value(b)).collect();
    let mean = histogram
        .iter()
        .zip(&values)
        .fold(0.0, |acc, (&(_, count), v)| acc + count as f64 * v)
        / shots;
    let squares = histogram
        .iter()
        .zip(&values)
        .fold(0.0, |acc, (&(_, count), v)| {
            acc + count as f64 * (v - mean) * (v - mean)
        });
    (mean, squares / (shots - 1.0))
}

/// The `(m_k, c_ok s_k)` pairs of a part, for the readers of counted
/// outcomes in [`crate::readout_mitigation`].
impl Part {
    pub(crate) fn terms(&self) -> &[(u64, f64)] {
        &self.terms
    }

    /// A part from its `(m_k, c_ok s_k)` pairs, for
    /// [`crate::coefficient_splitting`], whose coefficients are shares.
    pub(crate) fn from_terms(observable: usize, terms: Vec<(u64, f64)>) -> Self {
        Self {
            observable,
            half_range: terms.iter().fold(0.0, |acc, &(_, c)| acc + c.abs()),
            terms,
        }
    }
}

/// [`moments`] for [`crate::readout_mitigation`], whose per-shot values are
/// the mitigated ones.
pub(crate) fn histogram_moments(
    histogram: &[(usize, u64)],
    shots: f64,
    value: impl Fn(usize) -> f64,
) -> (f64, f64) {
    moments(histogram, shots, value)
}

/// Read one observable diagonal in the measured basis from outcomes counted
/// elsewhere — a hardware backend's histogram — the way [`estimate`] reads
/// one group's own shots.
///
/// The observable is `constant + Σ_k c_k (−1)^{|b ∧ m_k|}` on an outcome
/// `b`, with `terms` the pairs `(m_k, c_k)`: each mask the outcome bits the
/// `Z` string is read on, each coefficient with whatever sign the basis
/// change gave it. The estimate is the constant plus the sample mean of the
/// per-shot value, and its standard error `√(s²/N)` with `s²` the unbiased
/// sample variance of that value: every covariance between terms read from
/// the same outcomes is included exactly, as in a group of [`estimate`].
/// `histogram` is `(outcome, count)` pairs, the shape of
/// [`measure::histogram`]; zero counts are allowed and contribute nothing.
///
/// # Errors
/// [`QError::InvalidInput`] for a non-finite constant or coefficient, a
/// histogram whose counts sum to fewer than [`MIN_GROUP_SHOTS`] (the
/// variance divides by `N − 1`), or one that repeats an outcome.
pub fn read_counts(
    constant: f64,
    terms: &[(u64, f64)],
    histogram: &[(usize, u64)],
) -> Result<Estimate> {
    if !constant.is_finite() || terms.iter().any(|&(_, c)| !c.is_finite()) {
        return Err(invalid(
            "pauli_estimation.terms",
            "the constant and every coefficient must be finite".into(),
        ));
    }
    let mut seen: Vec<usize> = histogram.iter().map(|&(b, _)| b).collect();
    seen.sort_unstable();
    if seen.windows(2).any(|w| w[0] == w[1]) {
        return Err(invalid(
            "pauli_estimation.histogram",
            "an outcome appears twice; a histogram has one entry per outcome".into(),
        ));
    }
    let shots = histogram
        .iter()
        .fold(0u64, |acc, &(_, c)| acc.saturating_add(c));
    if shots < MIN_GROUP_SHOTS as u64 {
        return Err(invalid(
            "pauli_estimation.histogram",
            format!("{shots} shots; at least {MIN_GROUP_SHOTS} are needed for a sample variance"),
        ));
    }
    let n = shots as f64;
    let (mean, variance) = moments(histogram, n, |b| {
        terms.iter().fold(0.0, |acc, &(mask, coefficient)| {
            acc + coefficient * measure::character(b, mask)
        })
    });
    Ok(Estimate {
        value: constant + mean,
        standard_error: (variance.max(0.0) / n).sqrt(),
    })
}

/// Bytes one group task holds: the rotated copy, the cumulative table and
/// the outcomes.
fn task_bytes(qubits: usize, shots: usize) -> u64 {
    measure::copy_bytes(qubits)
        .saturating_add(measure::copy_bytes(qubits) / 2)
        .saturating_add(8 * shots as u64)
}

/// Estimate the observables of `plan` from shots on `state`.
///
/// # Errors
/// [`QError::InvalidInput`] for a state on the wrong register, zero shots or
/// too few shots for the groups; [`QError::Unsupported`] above
/// [`measure::MAX_QUBITS`] qubits or [`measure::MAX_SHOTS`] shots;
/// [`QError::MemoryExceeded`] when the settings sampled concurrently do not
/// fit the budget; [`QError::Cancelled`].
pub fn estimate(ctx: &Ctx, state: &Statevector, plan: &Plan, options: &Options) -> Result<Sample> {
    ctx.check_cancelled()?;
    measure::check_register(state, plan.qubits)?;
    let estimates: Vec<Estimate> = plan
        .constants
        .iter()
        .map(|&value| Estimate {
            value,
            standard_error: 0.0,
        })
        .collect();
    if plan.groups() == 0 {
        // Nothing but constants: there is nothing to measure.
        return Ok(Sample {
            estimates,
            shots: Vec::new(),
            total_shots: 0,
            variances: GroupVariances { values: Vec::new() },
            strings: Vec::new(),
        });
    }
    measure::check_shots(options.shots)?;
    let shots = allocate(plan, options.shots, &options.allocation)?;
    let largest = shots.iter().copied().max().unwrap_or(0);
    let concurrent = rayon::current_num_threads().min(plan.groups()) as u64;
    let needed = concurrent.saturating_mul(task_bytes(plan.qubits, largest));
    if needed >= MemoryBudget::THRESHOLD {
        ctx.memory().check(needed)?;
    }
    let seed = options.seed.unwrap_or_else(|| ctx.seed());

    let results: Vec<Result<GroupResult>> = (0..plan.groups())
        .into_par_iter()
        .map(|g| {
            sample_group(
                ctx,
                state,
                &plan.grouping.groups[g],
                &plan.parts[g],
                shots[g],
                measure::derive_seed(seed, STREAM, g as u64),
            )
        })
        .collect();

    let results: Vec<GroupResult> = results.into_iter().collect::<Result<_>>()?;
    Ok(fold(plan, estimates, shots, results))
}

/// Add the groups' results up in group order: the serial fold of
/// [`estimate`], shared with [`read_histograms`].
fn fold(
    plan: &Plan,
    mut estimates: Vec<Estimate>,
    shots: Vec<usize>,
    results: Vec<GroupResult>,
) -> Sample {
    let mut variance = vec![0.0; plan.observables()];
    let mut variances = Vec::with_capacity(plan.groups());
    let mut strings = Vec::new();
    for (g, result) in results.into_iter().enumerate() {
        for (part, (mean, s2)) in plan.parts[g]
            .iter()
            .zip(result.means.iter().zip(&result.variances))
        {
            estimates[part.observable].value += mean;
            variance[part.observable] += s2 / shots[g] as f64;
        }
        variances.push(result.variances);
        strings.extend(result.strings);
    }
    for (estimate, v) in estimates.iter_mut().zip(&variance) {
        estimate.standard_error = v.sqrt();
    }
    strings.sort_by_key(|entry| entry.0);
    Sample {
        estimates,
        total_shots: shots.iter().sum(),
        shots,
        variances: GroupVariances { values: variances },
        strings,
    }
}

/// The counted outcomes of every group of `plan`, as [`estimate`] draws
/// them: group `g` from the stream `derive_seed(seed, STREAM, g)` with the
/// shots [`allocate`] gives it. [`read_histograms`] on the result is
/// [`estimate`] to the bit; the counts themselves are what a resampling
/// error bar ([`crate::bootstrap`]) redraws from.
///
/// # Errors
/// As [`estimate`]; [`QError::InvalidInput`] for a plan with nothing to
/// measure.
pub fn sample_histograms(
    ctx: &Ctx,
    state: &Statevector,
    plan: &Plan,
    options: &Options,
) -> Result<Vec<Vec<(usize, u64)>>> {
    ctx.check_cancelled()?;
    measure::check_register(state, plan.qubits)?;
    measure::check_shots(options.shots)?;
    let shots = allocate(plan, options.shots, &options.allocation)?;
    let largest = shots.iter().copied().max().unwrap_or(0);
    let concurrent = rayon::current_num_threads().min(plan.groups()) as u64;
    let needed = concurrent.saturating_mul(task_bytes(plan.qubits, largest));
    if needed >= MemoryBudget::THRESHOLD {
        ctx.memory().check(needed)?;
    }
    let seed = options.seed.unwrap_or_else(|| ctx.seed());
    let results: Vec<Result<Vec<(usize, u64)>>> = (0..plan.groups())
        .into_par_iter()
        .map(|g| {
            ctx.check_cancelled()?;
            let outcomes = measure::sample_after(
                ctx,
                state,
                &plan.grouping.groups[g].circuit,
                shots[g],
                measure::derive_seed(seed, STREAM, g as u64),
            )?;
            Ok(measure::histogram(outcomes))
        })
        .collect();
    results.into_iter().collect()
}

/// Estimate the observables of `plan` from counted outcomes, one histogram
/// a group in group order — those of [`sample_histograms`], a resampling of
/// them, or a device's. Each histogram is `(outcome, count)` pairs in
/// strictly ascending outcome order.
///
/// # Errors
/// [`QError::InvalidInput`] for a number of histograms other than the
/// plan's groups, an outcome outside the register, outcomes out of order or
/// repeated, or a group with fewer than [`MIN_GROUP_SHOTS`] shots.
pub fn read_histograms(plan: &Plan, histograms: &[Vec<(usize, u64)>]) -> Result<Sample> {
    if histograms.len() != plan.groups() {
        return Err(invalid(
            "pauli_estimation.histograms",
            format!(
                "{} histograms for {} groups",
                histograms.len(),
                plan.groups()
            ),
        ));
    }
    let estimates: Vec<Estimate> = plan
        .constants
        .iter()
        .map(|&value| Estimate {
            value,
            standard_error: 0.0,
        })
        .collect();
    let mut shots = Vec::with_capacity(histograms.len());
    let mut results = Vec::with_capacity(histograms.len());
    for (g, histogram) in histograms.iter().enumerate() {
        let outside = histogram
            .last()
            .is_some_and(|&(b, _)| plan.qubits < 64 && (b as u64) >> plan.qubits != 0);
        if outside || histogram.windows(2).any(|w| w[0].0 >= w[1].0) {
            return Err(invalid(
                "pauli_estimation.histograms",
                format!(
                    "the histogram of group {g} is not in ascending outcome order on {} qubits",
                    plan.qubits
                ),
            ));
        }
        let total = histogram
            .iter()
            .fold(0u64, |acc, &(_, c)| acc.saturating_add(c));
        let n = usize::try_from(total).unwrap_or(usize::MAX);
        if n < MIN_GROUP_SHOTS {
            return Err(invalid(
                "pauli_estimation.histograms",
                format!(
                    "group {g} has {n} shots; at least {MIN_GROUP_SHOTS} are needed for a \
                     sample variance"
                ),
            ));
        }
        results.push(read_group(
            &plan.grouping.groups[g],
            &plan.parts[g],
            histogram,
            n as f64,
        ));
        shots.push(n);
    }
    Ok(fold(plan, estimates, shots, results))
}

/// Group the strings of `observables`, sample every group and estimate each
/// observable with its standard error.
///
/// # Errors
/// The refusals of [`plan`] and [`estimate`].
pub fn run(
    ctx: &Ctx,
    state: &Statevector,
    observables: &[Observable],
    options: &Options,
) -> Result<Report> {
    let plan = plan(ctx, observables, &options.grouping)?;
    let sample = estimate(ctx, state, &plan, options)?;
    Ok(Report { plan, sample })
}

/// The exact single-shot variance of every part of `plan` in `state`: the
/// variance of `v_og` under the Born distribution of the rotated state. An
/// oracle — a quantum computer cannot evaluate it — for validating the
/// estimator and for sizing a run on a state that is known classically.
///
/// # Errors
/// As [`measure::check_register`] and [`measure::distribution_after`].
pub fn exact_variances(ctx: &Ctx, state: &Statevector, plan: &Plan) -> Result<GroupVariances> {
    measure::check_register(state, plan.qubits)?;
    let mut values = Vec::with_capacity(plan.groups());
    for (group, parts) in plan.grouping.groups.iter().zip(&plan.parts) {
        ctx.check_cancelled()?;
        let distribution = measure::distribution_after(ctx, state, &group.circuit)?;
        let mut row = Vec::with_capacity(parts.len());
        for part in parts {
            let (mut mean, mut second) = (0.0, 0.0);
            for (b, p) in distribution.iter().enumerate() {
                let v = part.value(b);
                mean += p * v;
                second += p * v * v;
            }
            row.push(mean.mul_add(-mean, second).max(0.0));
        }
        values.push(row);
    }
    Ok(GroupVariances { values })
}

fn check_layout(plan: &Plan, variances: &GroupVariances) -> Result<()> {
    let matches = variances.values.len() == plan.groups()
        && variances
            .values
            .iter()
            .zip(&plan.parts)
            .all(|(row, parts)| row.len() == parts.len());
    if !matches {
        return Err(invalid(
            "variances",
            "the variances are not laid out as this plan's parts".into(),
        ));
    }
    if variances
        .values
        .iter()
        .flatten()
        .any(|v| !(v.is_finite() && *v >= 0.0))
    {
        return Err(invalid(
            "variances",
            "a variance is negative or not finite".into(),
        ));
    }
    Ok(())
}

/// `Var(Ô_o) = Σ_g σ_og² / n_g` for every observable.
///
/// # Errors
/// [`QError::InvalidInput`] when the variances or shots do not match the
/// plan, or a group has no shots.
pub fn predicted_variances(
    plan: &Plan,
    variances: &GroupVariances,
    shots: &[usize],
) -> Result<Vec<f64>> {
    check_layout(plan, variances)?;
    if shots.len() != plan.groups() || shots.contains(&0) {
        return Err(invalid(
            "shots",
            "one positive shot count per group is required".into(),
        ));
    }
    let mut out = vec![0.0; plan.observables()];
    for (g, parts) in plan.parts.iter().enumerate() {
        for (part, v) in parts.iter().zip(&variances.values[g]) {
            out[part.observable] += v / shots[g] as f64;
        }
    }
    Ok(out)
}

/// The fractions `f_g ∝ σ_og` that minimise the variance of one observable.
///
/// # Errors
/// [`QError::InvalidInput`] for mismatched variances or an observable out of
/// range, and when a group would receive nothing — it holds no part of this
/// observable, or one with zero variance — because every group of a plan
/// must be sampled.
pub fn variance_optimal_fractions(
    plan: &Plan,
    variances: &GroupVariances,
    observable: usize,
) -> Result<Vec<f64>> {
    check_layout(plan, variances)?;
    if observable >= plan.observables() {
        return Err(invalid(
            "observable",
            format!("observable {observable} of {}", plan.observables()),
        ));
    }
    let mut sigma = vec![0.0; plan.groups()];
    for (g, parts) in plan.parts.iter().enumerate() {
        for (part, v) in parts.iter().zip(&variances.values[g]) {
            if part.observable == observable {
                sigma[g] = v.sqrt();
            }
        }
    }
    if let Some(g) = sigma.iter().position(|s| *s <= 0.0) {
        return Err(invalid(
            "allocation",
            format!(
                "group {g} has no variance for observable {observable}; a variance-optimal \
                 allocation would leave it unsampled"
            ),
        ));
    }
    let total = sigma.iter().fold(0.0, |acc, s| acc + s);
    Ok(sigma.iter().map(|s| s / total).collect())
}

/// A precision target for every observable at once.
#[derive(Debug, Clone, PartialEq)]
pub struct Target {
    /// Largest acceptable error of any observable.
    pub epsilon: f64,
    /// Probability that some observable misses by more than `epsilon`.
    pub failure_probability: f64,
    /// How the shots would be divided.
    pub allocation: Allocation,
}

/// A number of shots and what it rests on.
#[derive(Debug, Clone, PartialEq)]
pub struct ShotCount {
    /// Total shots: state preparations.
    pub total: u64,
    /// Shots for each group, summing to `total`.
    pub per_group: Vec<u64>,
    /// Whether the count is a theorem or an approximation.
    pub basis: Confidence,
}

/// The a-priori cost of a precision target.
#[derive(Debug, Clone, PartialEq)]
pub struct Account {
    /// Observables that need measurement: the `L` of the union bound.
    pub observables: usize,
    /// Number of measurement settings.
    pub groups: usize,
    /// `max_o Σ_g λ_og² / f_g`: the worst-case variance of one shot of the
    /// whole budget.
    pub worst_case_factor: f64,
    /// Hoeffding with a union bound: sufficient for every state.
    pub hoeffding: ShotCount,
    /// `max_o Σ_g σ_og² / f_g` from the supplied variances.
    pub variance_factor: Option<f64>,
    /// The central-limit estimate, when variances were supplied.
    pub clt: Option<ShotCount>,
}

fn per_group(real_shots: f64, fractions: &[f64], basis: Confidence) -> Result<ShotCount> {
    let mut per_group = Vec::with_capacity(fractions.len());
    let mut total: u64 = 0;
    for f in fractions {
        let n = stats::ceil_count(real_shots * f)?.max(MIN_GROUP_SHOTS as u64);
        total = total.checked_add(n).ok_or_else(|| QError::Unsupported {
            what: "a shot count beyond 64 bits".into(),
            hint: Some("loosen the target".into()),
        })?;
        per_group.push(n);
    }
    Ok(ShotCount {
        total,
        per_group,
        basis,
    })
}

/// Shots needed for every observable of `plan` to be within
/// `target.epsilon` with probability `1 − target.failure_probability`.
///
/// The Hoeffding count is always returned. The central-limit count is
/// returned when `variances` are supplied — from [`Sample::variances`] of a
/// pilot run or from [`exact_variances`].
///
/// # Errors
/// As [`stats::check_target`] and [`fractions`]; [`QError::InvalidInput`]
/// for variances that do not match the plan or a plan with nothing to
/// measure; [`QError::Unsupported`] for a count beyond 64 bits.
pub fn sample_complexity(
    plan: &Plan,
    target: &Target,
    variances: Option<&GroupVariances>,
) -> Result<Account> {
    let measured = plan.measured();
    stats::check_target(target.epsilon, target.failure_probability, measured)?;
    let fractions = fractions(plan, &target.allocation)?;
    let factor = |value: &dyn Fn(usize, usize) -> f64| {
        let mut per_observable = vec![0.0; plan.observables()];
        for (g, parts) in plan.parts.iter().enumerate() {
            for (i, part) in parts.iter().enumerate() {
                per_observable[part.observable] += value(g, i) / fractions[g];
            }
        }
        per_observable.iter().fold(0.0, |acc: f64, v| acc.max(*v))
    };
    let epsilon2 = target.epsilon * target.epsilon;
    let worst_case_factor = factor(&|g, i| plan.parts[g][i].half_range.powi(2));
    let multiplier = stats::hoeffding_multiplier(measured, target.failure_probability);
    let hoeffding = per_group(
        multiplier * worst_case_factor / epsilon2,
        &fractions,
        Confidence::Bound,
    )?;
    let (variance_factor, clt) = match variances {
        None => (None, None),
        Some(variances) => {
            check_layout(plan, variances)?;
            let variance_factor = factor(&|g, i| variances.values[g][i]);
            let z = stats::normal_two_sided_quantile(target.failure_probability / measured as f64)?;
            let count = per_group(
                z * z * variance_factor / epsilon2,
                &fractions,
                Confidence::Estimate,
            )?;
            (Some(variance_factor), Some(count))
        }
    };
    Ok(Account {
        observables: measured,
        groups: plan.groups(),
        worst_case_factor,
        hoeffding,
        variance_factor,
        clt,
    })
}
