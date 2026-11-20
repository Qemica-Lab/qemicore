//! The energy readout of the estimate verb: the energy of the state from a
//! measurement run of its own, by one of three schemes, with an optional
//! bootstrap interval over the shots.
//!
//! The estimate verb measures the matrices and the four scalars together
//! and reports the energy as one grouped observable. The schemes here aim
//! at the energy alone. Each is a method of `qemicore_estim` with its own
//! card; this module is the request, the seed plumbing and the record.
//!
//! - `grouped`: the Hamiltonian as one grouped observable, weight-
//!   proportional shots — what the other schemes are compared with.
//! - `coefficient_splitting`
//!   ([`qemicore_estim::coefficient_splitting`]): overlapping groups, the
//!   coefficient of a shared string divided among them, shares and shot
//!   fractions optimised for a **proxy** state the request names. The
//!   estimate is unbiased whatever the proxy; its variance is not, and a
//!   poor proxy can lose to the plain grouping, so no proxy is assumed: the
//!   request must give one. The record states the variance factor of the
//!   split and of the partition on the proxy and, since the measured state
//!   is known to the simulator, on the measured state.
//! - `purified_rdm` ([`qemicore_estim::purification`]): the spin-orbital
//!   two-particle matrix measured by grouped Pauli strings, projected onto
//!   the two-positivity conditions, and the energy contracted from it. Off
//!   unless asked for: the purified energy is biased, and the library
//!   measured it 15 to 19 per cent better than the raw one on H2 and 3.3
//!   times worse on H4 under shot noise.
//!
//! A fourth scheme, basis-rotation fragments on the sector simulator, was
//! removed on 2026-11-18: its variance was above the grouped estimate's on
//! every system tried and no circuit of its rotations existed.
//!
//! # The bootstrap
//!
//! With `bootstrap`, the counted outcomes of every setting are resampled
//! ([`qemicore_estim::bootstrap`]) and the scheme's statistic recomputed on
//! each resampling. Both intervals are reported, the percentile one and the
//! basic one; the headline is the percentile interval for the linear
//! schemes and the **basic** interval for the purified energy, whose
//! percentile interval lies on one side of the truth (it covered the exact
//! energy in none of the library's experiments).
//!
//! # Seeds and determinism
//!
//! The readout is a run of its own, seeded with the request's seed, like
//! the property readout; the bootstrap draws from a stream derived from the
//! same seed. Sampling, the purification and the bootstrap are bitwise
//! independent of the thread count.
//!
//! # Identity
//!
//! The block is absent from a request that has none, whose content hash is
//! what it was. Inside the block every default is written in on
//! resolution, so a default spelled out and a default left out are one
//! request.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_corr::casci::Sector;
use qemicore_estim::observable::Observable;
use qemicore_estim::{
    bootstrap, coefficient_splitting, grouping, measure, pauli_estimation, purification, rdm,
};
use qemicore_sim::statevector::Statevector;
use serde::{Deserialize, Serialize};

use super::estimate::Commutation;
use super::invalid;
use super::prepare::{self, Fermion, StateSpec};

/// Stream of the bootstrap of a readout, apart from the measurement
/// streams the same seed feeds.
const BOOTSTRAP_STREAM: u64 = 0x656e_6572_6779_5f62;

// ───────────────────────────── the request ─────────────────────────────

/// How the energy is measured.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Scheme {
    /// The Hamiltonian as one grouped observable.
    Grouped {
        /// Which strings share a setting.
        #[serde(default)]
        commutation: Commutation,
    },
    /// Overlapping groups with split coefficients, optimised for a proxy.
    CoefficientSplitting {
        /// Which strings share a setting.
        #[serde(default)]
        commutation: Commutation,
        /// `"earlier"` (the default): each group is also offered the strings
        /// of the groups opened before it. `"none"`: the partition, with
        /// only the shot fractions optimised.
        #[serde(default)]
        overlap: Option<String>,
        /// Weight of the maximally mixed state's covariance beside the
        /// proxy's, in `[0, 1]`; `0.01` when absent.
        #[serde(default)]
        regularisation: Option<f64>,
        /// Most sweeps over the shared strings; `1000` when absent.
        #[serde(default)]
        max_sweeps: Option<usize>,
        /// Relative decrease of the objective that ends the sweeps; `1e-7`
        /// when absent.
        #[serde(default)]
        tolerance: Option<f64>,
        /// The classically known state the shares are optimised for, as the
        /// prepare verb specifies a state. Required: none is assumed.
        proxy: StateSpec,
    },
    /// The energy contracted from the purified two-particle matrix.
    PurifiedRdm {
        /// Which strings share a setting.
        #[serde(default)]
        commutation: Commutation,
        /// Most steps of the projection; `500` when absent.
        #[serde(default)]
        max_iterations: Option<usize>,
        /// Feasibility at which the projection stops; `1e-6` when absent.
        #[serde(default)]
        tolerance: Option<f64>,
    },
}

impl Scheme {
    const fn name(&self) -> &'static str {
        match self {
            Self::Grouped { .. } => "grouped",
            Self::CoefficientSplitting { .. } => "coefficient_splitting",
            Self::PurifiedRdm { .. } => "purified_rdm",
        }
    }
}

/// A bootstrap over the shots of the readout.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bootstrap {
    /// Resamplings; `200` when absent.
    #[serde(default)]
    pub replicas: Option<usize>,
    /// Confidence level of the intervals, in `(0, 1)`; `0.95` when absent.
    #[serde(default)]
    pub level: Option<f64>,
}

/// The energy readout of the estimate verb.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnergyReadout {
    /// How the energy is measured.
    pub scheme: Scheme,
    /// Total shots of the readout: state preparations, counted apart from
    /// those of the matrices.
    pub shots: usize,
    /// A bootstrap interval over the shots; `null` and absent are one
    /// request without one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bootstrap: Option<Bootstrap>,
}

const OVERLAPS: [(&str, coefficient_splitting::Overlap); 2] = [
    ("earlier", coefficient_splitting::Overlap::Earlier),
    ("none", coefficient_splitting::Overlap::None),
];

fn one_of(field: &str, value: &mut Option<String>, allowed: &[&str]) -> Result<()> {
    let spelled = value
        .as_deref()
        .unwrap_or(allowed[0])
        .trim()
        .to_ascii_lowercase();
    if !allowed.contains(&spelled.as_str()) {
        return Err(invalid(
            field,
            format!("expected one of {}; got {spelled:?}", allowed.join(", ")),
        ));
    }
    *value = Some(spelled);
    Ok(())
}

/// Write every default of the block in and refuse what is out of range,
/// so that the resolved request is the identity.
#[allow(
    clippy::too_many_lines,
    reason = "one arm per scheme: every default and every range"
)]
pub(super) fn resolve(readout: &mut EnergyReadout) -> Result<()> {
    if readout.shots == 0 {
        return Err(invalid(
            "estimate.energy.shots",
            "a readout measures at least one shot per setting; give the total number of shots",
        ));
    }
    match &mut readout.scheme {
        Scheme::Grouped { .. } => {}
        Scheme::CoefficientSplitting {
            overlap,
            regularisation,
            max_sweeps,
            tolerance,
            proxy,
            ..
        } => {
            let defaults = coefficient_splitting::Options::default();
            one_of(
                "estimate.energy.scheme.overlap",
                overlap,
                &OVERLAPS.map(|(name, _)| name),
            )?;
            let eta = *regularisation.get_or_insert(defaults.regularisation);
            if !(eta.is_finite()
                && (0.0..=coefficient_splitting::MAX_REGULARISATION).contains(&eta))
            {
                return Err(invalid(
                    "estimate.energy.scheme.regularisation",
                    format!(
                        "a weight in [0, {}]; got {eta}",
                        coefficient_splitting::MAX_REGULARISATION
                    ),
                ));
            }
            max_sweeps.get_or_insert(defaults.max_sweeps);
            let tolerance = *tolerance.get_or_insert(defaults.tolerance);
            if !(tolerance.is_finite() && tolerance >= 0.0) {
                return Err(invalid(
                    "estimate.energy.scheme.tolerance",
                    format!("a non-negative finite tolerance; got {tolerance}"),
                ));
            }
            prepare::resolve_state_spec(proxy, "estimate.energy.scheme.proxy")?;
        }
        Scheme::PurifiedRdm {
            max_iterations,
            tolerance,
            ..
        } => {
            let iterations = *max_iterations.get_or_insert(purification::DEFAULT_MAX_ITERATIONS);
            if iterations == 0 {
                return Err(invalid(
                    "estimate.energy.scheme.max_iterations",
                    "at least one step of the projection",
                ));
            }
            let tolerance = *tolerance.get_or_insert(purification::DEFAULT_TOLERANCE);
            if !(tolerance.is_finite() && tolerance > 0.0) {
                return Err(invalid(
                    "estimate.energy.scheme.tolerance",
                    format!("a positive finite tolerance; got {tolerance}"),
                ));
            }
        }
    }
    if let Some(spec) = &mut readout.bootstrap {
        let defaults = bootstrap::Options::default();
        let replicas = *spec.replicas.get_or_insert(defaults.replicas);
        if !(bootstrap::MIN_REPLICAS..=bootstrap::MAX_REPLICAS).contains(&replicas) {
            return Err(invalid(
                "estimate.energy.bootstrap.replicas",
                format!(
                    "{} to {} resamplings; got {replicas}",
                    bootstrap::MIN_REPLICAS,
                    bootstrap::MAX_REPLICAS
                ),
            ));
        }
        let level = *spec.level.get_or_insert(defaults.level);
        if !(level.is_finite() && level > 0.0 && level < 1.0) {
            return Err(invalid(
                "estimate.energy.bootstrap.level",
                format!("a confidence level in (0, 1); got {level}"),
            ));
        }
    }
    Ok(())
}

// ───────────────────────────── the result ─────────────────────────────

/// One bootstrap interval of a statistic.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct IntervalDoc {
    /// What the statistic is.
    pub statistic: &'static str,
    /// The statistic on the shots as measured.
    pub value: f64,
    /// The mean of the replicas.
    pub mean: f64,
    /// Their standard deviation: the bootstrap standard error.
    pub standard_error: f64,
    /// `mean − value`: the bootstrap estimate of the bias.
    pub bias: f64,
    /// The percentile interval.
    pub percentile: [f64; 2],
    /// The basic interval: the percentiles reflected about the value.
    pub basic: [f64; 2],
    /// Which of the two is the headline: `"percentile"` for a linear
    /// estimate, `"basic"` for the purified energy.
    pub headline: &'static str,
    /// The headline interval.
    pub interval: [f64; 2],
}

/// What a bootstrap of the readout found.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BootstrapDoc {
    /// Resamplings made.
    pub replicas: usize,
    /// Confidence level of the intervals.
    pub level: f64,
    /// `"estimate"`: the intervals rest on the resampling distribution
    /// resembling the sampling distribution, which is not a theorem at any
    /// finite number of shots.
    pub basis: &'static str,
    /// One entry per statistic of the scheme.
    pub intervals: Vec<IntervalDoc>,
    /// What the intervals do and do not cover.
    pub note: &'static str,
}

/// What the coefficient splitting did.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SplittingDoc {
    /// The proxy, as the prepare verb reports a state.
    pub proxy: prepare::StateDoc,
    /// The overlap rule.
    pub overlap: String,
    /// `η`.
    pub regularisation: f64,
    /// Strings of the Hamiltonian that are measured.
    pub strings: usize,
    /// Memberships of strings in groups.
    pub memberships: usize,
    /// Strings in more than one group.
    pub shared: usize,
    /// Sweeps made.
    pub sweeps: usize,
    /// Whether the last sweep fell below the tolerance.
    pub converged: bool,
    /// `N·Var` of the partition with its optimal fractions, on the
    /// regularised proxy.
    pub proxy_partition_factor: f64,
    /// `N·Var` of the split plan, on the regularised proxy.
    pub proxy_split_factor: f64,
    /// `N·Var` of the partition with those fractions, on the measured
    /// state (exact variances of the simulated state).
    pub state_partition_factor: f64,
    /// `N·Var` of the split plan with its fractions, on the measured state.
    /// Above `state_partition_factor` when the proxy served badly.
    pub state_split_factor: f64,
}

/// What the purification did.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PurificationDoc {
    /// The energy contracted from the matrices as measured.
    pub raw_energy: f64,
    /// Steps of the projection.
    pub iterations: usize,
    /// Whether the feasibility tolerance was met.
    pub converged: bool,
    /// The feasibility residual reached.
    pub residual: f64,
    /// Smallest eigenvalues of the D, Q and G matrices as measured.
    pub smallest_eigenvalues_before: [f64; 3],
    /// The same after the projection.
    pub smallest_eigenvalues_after: [f64; 3],
    /// What the purified energy is and is not.
    pub note: &'static str,
}

/// The energy readout of a result.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EnergyReadoutDoc {
    /// The scheme, by name.
    pub scheme: &'static str,
    /// The energy, core energy as the request asks.
    pub value: f64,
    /// The standard error of a linear scheme; absent for the purified
    /// energy, which has no closed-form error bar.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub standard_error: Option<f64>,
    /// State preparations spent.
    pub shots: u64,
    /// Measurement settings: the groups.
    pub settings: usize,
    /// Shots of each setting.
    pub shots_per_setting: Vec<u64>,
    /// The seed of the measurement streams.
    pub seed: u64,
    /// The coefficient splitting, when that is the scheme.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub splitting: Option<SplittingDoc>,
    /// The purification, when that is the scheme.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub purification: Option<PurificationDoc>,
    /// The bootstrap, when asked for.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bootstrap: Option<BootstrapDoc>,
    /// What the readout is.
    pub note: &'static str,
}

const NOTE: &str = "a measurement run of its own, seeded with the request's seed; its state \
                    preparations are counted apart from those of the matrices and the scalars";

const BOOTSTRAP_NOTE: &str = "each measurement setting is resampled on its own, keeping its \
    shots; the percentile interval is the pair of replica quantiles and the basic interval \
    reflects them about the value. For a purified energy the percentile interval lies on one \
    side of the truth and the basic interval, the headline, still undercovers";

const PURIFIED_NOTE: &str = "the energy contracted from the two-particle matrix nearest the \
    measured one that meets the two-positivity (DQG) conditions. Biased: too high on average \
    for a ground state. Measured in the library under shot noise: 15 to 19 per cent closer to \
    the exact energy than the raw contraction on H2, 3.3 times further on H4. No standard error \
    is stated; ask for the bootstrap";

// ───────────────────────────── execution ─────────────────────────────

fn interval(
    statistic: &'static str,
    found: &bootstrap::Interval,
    headline: &'static str,
) -> IntervalDoc {
    let percentile = [found.lower, found.upper];
    let basic = [found.basic_lower, found.basic_upper];
    IntervalDoc {
        statistic,
        value: found.value,
        mean: found.mean,
        standard_error: found.standard_error,
        bias: found.bias,
        percentile,
        basic,
        headline,
        interval: if headline == "basic" {
            basic
        } else {
            percentile
        },
    }
}

/// Bootstrap `statistic` over `strata` with the request's seed.
fn resample<K, F>(
    ctx: &Ctx,
    spec: Option<Bootstrap>,
    seed: u64,
    strata: &[Vec<(K, u64)>],
    labels: &[(&'static str, &'static str)],
    statistic: F,
) -> Result<Option<BootstrapDoc>>
where
    K: Copy + Send + Sync,
    F: Fn(&[Vec<(K, u64)>]) -> Result<Vec<f64>> + Sync,
{
    let Some(spec) = spec else {
        return Ok(None);
    };
    let defaults = bootstrap::Options::default();
    let options = bootstrap::Options {
        replicas: spec.replicas.unwrap_or(defaults.replicas),
        seed: Some(measure::derive_seed(seed, BOOTSTRAP_STREAM, 0)),
        level: spec.level.unwrap_or(defaults.level),
    };
    let out = bootstrap::run(ctx, strata, &options, statistic)?;
    Ok(Some(BootstrapDoc {
        replicas: out.replicas,
        level: out.level,
        basis: "estimate",
        intervals: out
            .intervals
            .iter()
            .zip(labels)
            .map(|(found, (name, headline))| interval(name, found, headline))
            .collect(),
        note: BOOTSTRAP_NOTE,
    }))
}

fn shots_of(histograms: &[Vec<(usize, u64)>]) -> Vec<u64> {
    histograms
        .iter()
        .map(|table| table.iter().map(|(_, count)| count).sum())
        .collect()
}

/// A grouped measurement of the Hamiltonian over `plan` with `allocation`.
fn grouped(
    ctx: &Ctx,
    state: &Statevector,
    plan: &pauli_estimation::Plan,
    allocation: pauli_estimation::Allocation,
    grouping: grouping::Options,
    readout: &EnergyReadout,
    seed: u64,
) -> Result<(f64, f64, Vec<u64>, Option<BootstrapDoc>)> {
    let options = pauli_estimation::Options {
        shots: readout.shots,
        allocation,
        seed: Some(seed),
        grouping,
    };
    let histograms = pauli_estimation::sample_histograms(ctx, state, plan, &options)?;
    let sample = pauli_estimation::read_histograms(plan, &histograms)?;
    let estimate = sample.estimates.first().ok_or_else(|| QError::Internal {
        location: "quantum::energy_readout".into(),
        message: "a grouped readout returned no estimate".into(),
    })?;
    let bootstrap = resample(
        ctx,
        readout.bootstrap,
        seed,
        &histograms,
        &[("energy", "percentile")],
        |strata| {
            Ok(vec![
                pauli_estimation::read_histograms(plan, strata)?
                    .estimates
                    .first()
                    .map_or(f64::NAN, |e| e.value),
            ])
        },
    )?;
    Ok((
        estimate.value,
        estimate.standard_error,
        shots_of(&histograms),
        bootstrap,
    ))
}

/// Run the energy readout of a resolved request.
///
/// `hamiltonian` is the Jordan–Wigner Hamiltonian of the dump as one
/// observable, core energy as the request asks; `state` the measured state.
///
/// # Errors
/// The refusals of the scheme's method, each in its own words.
#[allow(
    clippy::too_many_lines,
    reason = "one arm per scheme: the plan, the shots, the record"
)]
pub(super) fn run(
    ctx: &Ctx,
    readout: &EnergyReadout,
    seed: u64,
    fermion: &Fermion,
    hamiltonian: &Observable,
    state: &Statevector,
) -> Result<EnergyReadoutDoc> {
    ctx.check_cancelled()?;
    let scheme = readout.scheme.name();
    let record = |value: f64,
                  standard_error: Option<f64>,
                  shots_per_setting: Vec<u64>,
                  bootstrap: Option<BootstrapDoc>| EnergyReadoutDoc {
        scheme,
        value,
        standard_error,
        shots: shots_per_setting.iter().sum(),
        settings: shots_per_setting.len(),
        shots_per_setting,
        seed,
        splitting: None,
        purification: None,
        bootstrap,
        note: NOTE,
    };
    match &readout.scheme {
        Scheme::Grouped { commutation } => {
            let grouping = grouping::Options {
                commutation: (*commutation).into(),
            };
            let plan = pauli_estimation::plan(ctx, std::slice::from_ref(hamiltonian), &grouping)?;
            let (value, error, shots, bootstrap) = grouped(
                ctx,
                state,
                &plan,
                pauli_estimation::Allocation::WeightProportional,
                grouping,
                readout,
                seed,
            )?;
            Ok(record(value, Some(error), shots, bootstrap))
        }
        Scheme::CoefficientSplitting {
            commutation,
            overlap,
            regularisation,
            max_sweeps,
            tolerance,
            proxy,
        } => {
            let defaults = coefficient_splitting::Options::default();
            let grouping = grouping::Options {
                commutation: (*commutation).into(),
            };
            let overlap_name = overlap.clone().unwrap_or_else(|| OVERLAPS[0].0.to_owned());
            let options = coefficient_splitting::Options {
                grouping,
                overlap: OVERLAPS
                    .iter()
                    .find(|(name, _)| *name == overlap_name)
                    .map_or(defaults.overlap, |(_, overlap)| *overlap),
                regularisation: regularisation.unwrap_or(defaults.regularisation),
                max_sweeps: max_sweeps.unwrap_or(defaults.max_sweeps),
                tolerance: tolerance.unwrap_or(defaults.tolerance),
            };
            let built = prepare::build_state(ctx, fermion, proxy, None)?;
            let proxy_state = built.statevector(ctx)?;
            let split = coefficient_splitting::run(ctx, hamiltonian, &proxy_state, &options)?;
            let state_split_factor = coefficient_splitting::variance_factor(
                ctx,
                state,
                &split.plan,
                Some(&split.fractions),
            )?;
            let state_partition_factor = coefficient_splitting::variance_factor(
                ctx,
                state,
                &split.partition,
                Some(&split.partition_fractions),
            )?;
            let (value, error, shots, bootstrap) = grouped(
                ctx,
                state,
                &split.plan,
                pauli_estimation::Allocation::Fractions(split.fractions.clone()),
                grouping,
                readout,
                seed,
            )?;
            let mut doc = record(value, Some(error), shots, bootstrap);
            doc.splitting = Some(SplittingDoc {
                proxy: built.doc,
                overlap: overlap_name,
                regularisation: options.regularisation,
                strings: split.strings,
                memberships: split.memberships,
                shared: split.shared,
                sweeps: split.sweeps,
                converged: split.converged,
                proxy_partition_factor: split.partition_factor,
                proxy_split_factor: split.split_factor,
                state_partition_factor,
                state_split_factor,
            });
            Ok(doc)
        }
        Scheme::PurifiedRdm {
            commutation,
            max_iterations,
            tolerance,
        } => {
            let system = &fermion.system;
            let space = Sector {
                alpha: system.alpha,
                beta: system.beta,
            };
            let grouping = grouping::Options {
                commutation: (*commutation).into(),
            };
            let set = rdm::ObservableSet::new(
                state.qubits(),
                &rdm::Request {
                    two_body: true,
                    spatial_two_body: false,
                    imaginary_parts: false,
                },
            )?;
            let plan = pauli_estimation::plan(ctx, set.observables(), &grouping)?;
            let options = pauli_estimation::Options {
                shots: readout.shots,
                allocation: pauli_estimation::Allocation::WeightProportional,
                seed: Some(seed),
                grouping,
            };
            let histograms = pauli_estimation::sample_histograms(ctx, state, &plan, &options)?;
            let settings = purification::Options {
                max_iterations: max_iterations.unwrap_or(purification::DEFAULT_MAX_ITERATIONS),
                tolerance: tolerance.unwrap_or(purification::DEFAULT_TOLERANCE),
                ..purification::Options::new(space)
            };
            let missing = || QError::Internal {
                location: "quantum::energy_readout".into(),
                message: "the two-particle matrix that was asked for was not assembled".into(),
            };
            let purify = |strata: &[Vec<(usize, u64)>]| -> Result<(f64, purification::Output)> {
                let sample = pauli_estimation::read_histograms(&plan, strata)?;
                let estimated = set.assemble(&sample.estimates)?;
                let two = estimated.two.as_ref().ok_or_else(missing)?;
                let raw = rdm::energy(&estimated.one, two, &system.one_body, &system.two_body)?
                    + system.core_energy;
                Ok((raw, purification::run(ctx, two, &settings)?))
            };
            let energy_of = |out: &purification::Output| -> Result<f64> {
                Ok(
                    rdm::energy(&out.one, &out.two, &system.one_body, &system.two_body)?
                        + system.core_energy,
                )
            };
            let (raw, purified) = purify(&histograms)?;
            let value = energy_of(&purified)?;
            let bootstrap = resample(
                ctx,
                readout.bootstrap,
                seed,
                &histograms,
                &[("purified energy", "basic"), ("raw energy", "percentile")],
                |strata| {
                    let (raw, purified) = purify(strata)?;
                    Ok(vec![energy_of(&purified)?, raw])
                },
            )?;
            let mut doc = record(value, None, shots_of(&histograms), bootstrap);
            doc.purification = Some(PurificationDoc {
                raw_energy: raw,
                iterations: purified.iterations,
                converged: purified.converged,
                residual: purified.residual,
                smallest_eigenvalues_before: [
                    purified.before.d,
                    purified.before.q,
                    purified.before.g,
                ],
                smallest_eigenvalues_after: [purified.after.d, purified.after.q, purified.after.g],
                note: PURIFIED_NOTE,
            });
            Ok(doc)
        }
    }
}

/// What the capability document says of the readout.
pub(super) fn capabilities() -> serde_json::Value {
    let splitting = coefficient_splitting::Options::default();
    let resampling = bootstrap::Options::default();
    serde_json::json!({
        "member": "estimate.energy",
        "parameters": ["scheme", "shots", "bootstrap"],
        "schemes": {
            "grouped": {"parameters": ["commutation"],
                        "what": "the Hamiltonian as one grouped observable, weight-proportional shots"},
            "coefficient_splitting": {
                "library": "qemicore_estim::coefficient_splitting",
                "parameters": ["commutation", "overlap", "regularisation", "max_sweeps", "tolerance", "proxy"],
                "overlap": OVERLAPS.map(|(name, _)| name),
                "defaults": {"overlap": OVERLAPS[0].0, "regularisation": splitting.regularisation,
                             "max_sweeps": splitting.max_sweeps, "tolerance": splitting.tolerance},
                "proxy": "required: a state specification the shares are optimised for; none is assumed, because a poor proxy can lose to the plain grouping",
                "reported": "the variance factor of the split and of the partition, on the proxy and on the measured state",
                "measured": "LiH, fully commuting groups: 0.882 to 0.232 with the exact state as proxy and 2000 sweeps, 0.275 at the default 1000 sweeps and tolerance"},
            "purified_rdm": {
                "library": "qemicore_estim::purification",
                "parameters": ["commutation", "max_iterations", "tolerance"],
                "defaults": {"max_iterations": purification::DEFAULT_MAX_ITERATIONS, "tolerance": purification::DEFAULT_TOLERANCE},
                "default": "off: a scheme of its own that must be named",
                "error_bar": "none in closed form; the bootstrap, whose headline for it is the basic interval",
                "measured": PURIFIED_NOTE}
        },
        "bootstrap": {
            "library": "qemicore_estim::bootstrap",
            "parameters": ["replicas", "level"],
            "defaults": {"replicas": resampling.replicas, "level": resampling.level},
            "replicas": [bootstrap::MIN_REPLICAS, bootstrap::MAX_REPLICAS],
            "reported": ["value", "mean", "standard_error", "bias", "percentile", "basic", "headline", "interval"],
            "headline": {"grouped": "percentile", "coefficient_splitting": "percentile",
                         "purified_rdm": "basic"},
            "note": BOOTSTRAP_NOTE
        },
        "refused_with": "the exact estimator of the verb is not required: the readout is a sampled run of its own on the simulated state",
        "identity": "absent from a request that has none; inside the block every default is written in on resolution",
        "seed": "the request's seed; the bootstrap draws from a stream derived from it; results do not depend on the thread count",
        "max_qubits": rdm::MAX_SPIN_ORBITALS.min(measure::MAX_QUBITS)
    })
}
