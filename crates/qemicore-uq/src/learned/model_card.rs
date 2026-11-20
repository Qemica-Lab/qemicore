//! The model card of a learned rung.
//!
//! A model card states of an adaptive component: its identity and content-hashed
//! weights, a description of its training data, its validity domain, its
//! *measured* out-of-distribution behaviour, the conditions that trigger
//! fallback, and the deterministic default it replaces. A method card
//! describes an algorithm and is written by its author. A model card
//! describes one fitted object, and here it is **computed from that object**:
//! [`build`] takes a [`LearnedRung`] and, optionally, labelled probes, and
//! every number in the result is recomputed from them. Nothing in a card is
//! typed by hand, so a card cannot describe a model other than the one whose
//! hash it carries.
//!
//! The known failure modes are [`Finding`]s: conditions [`build`] tests for
//! and reports when they hold. An empty list means none of the tested
//! conditions held, not that the model has no failure modes.
//!
//! The statements of intended use and of what is out of scope are properties
//! of the model class, fixed in this file, with the rung's own levels and
//! population substituted in.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use serde::{Deserialize, Serialize};

use super::calibrate::{Calibration, STATISTIC, Sample, Score};
use super::descriptor::Contract;
use super::exchange::TEST as EXCHANGE_TEST;
use super::forces::{ForceCalibration, QUANTITY as FORCE_QUANTITY};
use super::gp::SearchReport;
use super::rung::{DropReason, IMPLEMENTATION, LearnedRung, SCHEMA as RUNG_SCHEMA, Split, Verdict};
use super::{MAX_RECORDS, invalid, too_large};

/// Schema of a model card.
pub const SCHEMA: &str = "qemicore.model-card/1";
/// What runs the model, and what does not.
pub const RUNTIME: &str = "native kernel regression: a Cholesky factorisation over plain arrays \
    and qemicore_tensor's symmetric eigensolver. No candle, burn or safetensors: none is an \
    approved dependency. Weights are workspace JSON with exact float round-tripping under a \
    blake3 content hash";
/// Number of model standard deviations of the raw interval the card reports
/// the coverage of, to show what the conformal interval replaces.
pub const MODEL_SIGMAS: f64 = 2.0;
/// Nominal coverage of that raw interval under a Gaussian: `erf(2/√2)`.
pub const MODEL_SIGMAS_COVERAGE: f64 = 0.954_499_736_103_641_6;

/// A configuration with a known reference, for measuring the rung.
#[derive(Debug, Clone, Copy)]
pub struct Probe<'a> {
    /// The descriptor.
    pub features: &'a [f64],
    /// The reference correction `E_high − E_low`, in Hartree.
    pub reference: f64,
}

/// The model's identity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Identity {
    /// Version of the model class.
    pub implementation: String,
    /// Schema of the rung file.
    pub schema: String,
    /// Content hash of the rung: weights, hyperparameters, calibration.
    pub hash: String,
    /// What evaluates it.
    pub runtime: String,
    /// Numbers stored as weights: regression weights plus the factor.
    pub weight_count: usize,
}

/// The fitted kernel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KernelCard {
    /// Its name.
    pub name: String,
    /// One length scale for every feature, in descriptor units.
    pub length_scale: f64,
    /// Noise-to-signal ratio.
    pub nugget: f64,
    /// Relative jitter added by escalation.
    pub jitter: f64,
    /// Signal variance, Hartree squared.
    pub signal_variance: f64,
    /// Constant mean, Hartree.
    pub mean: f64,
    /// Log marginal likelihood of the training data.
    pub log_marginal_likelihood: f64,
    /// The hyperparameter search, when one ran.
    pub search: Option<SearchReport>,
}

/// What the model was fitted to.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingCard {
    /// Name of the record set.
    pub dataset: String,
    /// Engine version that produced the records.
    pub engine: String,
    /// The population, as its owner declared it.
    pub system_class: String,
    /// Training configurations.
    pub count: usize,
    /// Gradient components used as derivative observations.
    pub derivative_observations: usize,
    /// Gradient components supplied and not used.
    pub unused_derivative_rows: usize,
    /// Atomic numbers present.
    pub elements: Vec<u8>,
    /// Smallest and largest atom count.
    pub atoms: (usize, usize),
    /// Smallest value of each feature.
    pub feature_min: Vec<f64>,
    /// Largest value of each feature.
    pub feature_max: Vec<f64>,
    /// Smallest and largest correction learned, Hartree.
    pub target: (f64, f64),
    /// Content hash over the training records.
    pub records_hash: String,
    /// Mean absolute leave-one-configuration-out error, Hartree.
    pub loo_mean_abs_error: f64,
    /// Largest absolute leave-one-configuration-out error, Hartree.
    pub loo_max_abs_error: f64,
}

/// The measured force interval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ForceCard {
    /// What the radius bounds.
    pub quantity: String,
    /// Held-out configurations it was measured on.
    pub count: usize,
    /// Nominal marginal coverage.
    pub nominal_coverage: f64,
    /// Radius of the ball, Hartree per Bohr.
    pub radius: f64,
    /// Mean held-out error norm, Hartree per Bohr.
    pub mean_error: f64,
    /// Largest held-out error norm.
    pub max_error: f64,
    /// Largest absolute held-out error in one component.
    pub max_component_error: f64,
}

/// The exchangeability tests run at every query.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExchangeCard {
    /// The envelope read as a conformal p-value, in words.
    pub envelope_test: String,
    /// The descriptor-space test, in words, or why it is not run.
    pub descriptor_test: String,
    /// Its level, when it is run.
    pub descriptor_level: Option<f64>,
    /// Lower bound on the probability that an exchangeable configuration
    /// passes every test and is covered: `coverage − 2(1 − keep)` with the
    /// descriptor test, `coverage + keep − 1` without.
    pub joint_level: f64,
    /// What a pass means.
    pub meaning: String,
}

/// The measured interval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CalibrationCard {
    /// The conformity score.
    pub score: Score,
    /// Held-out configurations.
    pub count: usize,
    /// Content hash over the held-out records.
    pub records_hash: String,
    /// Nominal marginal coverage.
    pub nominal_coverage: f64,
    /// Training-only bias, in the score's unit.
    pub bias: f64,
    /// Held-out score quantile, in the score's unit.
    pub quantile: f64,
    /// Smallest and largest half-width over the held-out set, Hartree.
    pub half_width: (f64, f64),
    /// Held-out configurations whose interval contains their reference.
    pub covered: usize,
    /// `covered / count`: in-sample, so at least the nominal level by
    /// construction. It checks the arithmetic, not the guarantee.
    pub empirical_coverage: f64,
    /// Mean absolute held-out error, Hartree.
    pub mean_abs_error: f64,
    /// Largest absolute held-out error, Hartree.
    pub max_abs_error: f64,
    /// Fraction of held-out references within [`MODEL_SIGMAS`] model
    /// deviations of the model's mean: what the model's own variance would
    /// have claimed, against [`MODEL_SIGMAS_COVERAGE`].
    pub model_sigma_coverage: f64,
}

/// The out-of-distribution rule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnvelopeCard {
    /// The statistic tested.
    pub statistic: String,
    /// The rule, in words.
    pub rule: String,
    /// Probability with which an exchangeable configuration passes.
    pub keep: f64,
    /// The threshold.
    pub threshold: f64,
    /// Held-out configurations that pass.
    pub held_out_kept: usize,
    /// Lower bound on the probability that an exchangeable configuration
    /// both passes and is covered: `coverage + keep − 1`.
    pub joint_level: f64,
}

/// The rung measured on probes drawn like the training data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InDistribution {
    /// Probes.
    pub count: usize,
    /// Probes inside the envelope.
    pub kept: usize,
    /// Kept probes whose interval contains the reference.
    pub kept_and_covered: usize,
    /// Mean absolute error of the corrected prediction over kept probes.
    pub mean_abs_error: f64,
    /// Largest absolute error over kept probes.
    pub max_abs_error: f64,
    /// Fraction of all probes within [`MODEL_SIGMAS`] model deviations.
    pub model_sigma_coverage: f64,
}

/// The rung measured on probes meant to lie outside the training data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutOfDistribution {
    /// Probes.
    pub count: usize,
    /// Probes the envelope dropped.
    pub dropped: usize,
    /// Mean absolute error the model would have made on the dropped probes.
    pub dropped_mean_abs_error: f64,
    /// Dropped probes on which that error exceeds the largest half-width
    /// issued on the held-out set: where dropping was demonstrably right.
    pub dropped_beyond_interval: usize,
    /// Probes the envelope kept.
    pub kept: usize,
    /// Kept probes whose reference lies outside the interval issued.
    pub kept_outside_interval: usize,
}

/// When the deterministic rung runs instead.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fallback {
    /// The level that runs.
    pub deterministic_default: String,
    /// The conditions, each a [`DropReason`] or an error.
    pub conditions: Vec<String>,
}

/// A condition [`build`] tested for and found.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "finding", rename_all = "snake_case", deny_unknown_fields)]
pub enum Finding {
    /// The kernel matrix needed jitter beyond the nugget to factor.
    JitterEscalated {
        /// The relative jitter used.
        jitter: f64,
    },
    /// The length scale chosen is a bound of the search: the likelihood had
    /// no interior maximum in range.
    LengthScaleAtBound {
        /// The length scale.
        length_scale: f64,
    },
    /// The nugget chosen is the upper bound of the search: the model reads
    /// the records as mostly noise.
    NuggetAtUpperBound {
        /// The nugget.
        nugget: f64,
    },
    /// The model's own variance under-covers on held-out data by more than
    /// two binomial standard errors: the kernel is misspecified for these
    /// data. The reported interval does not use it.
    ModelVarianceUnderCovers {
        /// Held-out coverage of the raw interval.
        coverage: f64,
        /// What a Gaussian would give.
        nominal: f64,
    },
    /// Held-out errors are more than twice the leave-one-out errors: the
    /// training-only estimate is optimistic for these data.
    HeldOutErrorExceedsLeaveOneOut {
        /// Ratio of the mean absolute errors.
        ratio: f64,
    },
    /// On in-distribution probes the fraction kept and covered fell below
    /// the joint level by more than two binomial standard errors.
    ProbeCoverageBelowJointLevel {
        /// The fraction observed.
        observed: f64,
        /// The level it should reach.
        level: f64,
    },
    /// Out-of-distribution probes passed the envelope.
    OutOfDistributionProbesKept {
        /// How many passed.
        kept: usize,
        /// Of how many.
        count: usize,
        /// How many of those had a reference outside the interval issued.
        outside_interval: usize,
    },
}

/// The card.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelCard {
    /// [`SCHEMA`].
    pub schema: String,
    /// The model's identity and weights.
    pub model: Identity,
    /// The cheap level corrected.
    pub low_level: String,
    /// The level corrected towards.
    pub high_level: String,
    /// The descriptor the rung is bound to.
    pub descriptor: Contract,
    /// The fitted kernel.
    pub kernel: KernelCard,
    /// The training data.
    pub training: TrainingCard,
    /// How training and held-out records were separated.
    pub split: Split,
    /// The measured interval.
    pub calibration: CalibrationCard,
    /// The out-of-distribution rule.
    pub envelope: EnvelopeCard,
    /// The exchangeability tests.
    pub exchangeability: ExchangeCard,
    /// The force interval, when the held-out records carried gradients.
    pub forces: Option<ForceCard>,
    /// Measured in-distribution behaviour, when probes were supplied.
    pub in_distribution: Option<InDistribution>,
    /// Measured out-of-distribution behaviour, when probes were supplied.
    pub out_of_distribution: Option<OutOfDistribution>,
    /// When the deterministic rung runs instead, and which.
    pub fallback: Fallback,
    /// What the rung is for.
    pub intended_use: String,
    /// What it is not for.
    pub out_of_scope: Vec<String>,
    /// Conditions tested for and found.
    pub known_failure_modes: Vec<Finding>,
}

impl ModelCard {
    /// Serialise the card.
    ///
    /// # Errors
    /// [`QError::Internal`] if serialisation fails.
    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string_pretty(self).map_err(|error| QError::Internal {
            location: "learned::model_card::to_json".into(),
            message: error.to_string(),
        })
    }

    /// The six statements every model card makes, reduced from
    /// this one: what a decision record refers to, read alike for a rung, a
    /// guess or a planner. Nothing is restated by hand; every field is
    /// composed from this card's own.
    #[must_use]
    pub fn general(&self) -> qemicore_common::provenance::model_card::ModelCard {
        let training = &self.training;
        let mut validity_domain = vec![
            format!(
                "corrects {} towards {}, for the population {:?}",
                self.low_level, self.high_level, training.system_class
            ),
            format!("elements {:?}", training.elements),
            format!("{} to {} atoms", training.atoms.0, training.atoms.1),
            format!(
                "descriptor features between {:?} and {:?}",
                training.feature_min, training.feature_max
            ),
        ];
        validity_domain.push(format!("envelope: {}", self.envelope.rule));
        let out_of_distribution = match &self.out_of_distribution {
            Some(measured) => format!(
                "{} out-of-distribution probes: {} dropped by the envelope, {} kept, {} of \
                 those outside the interval issued",
                measured.count, measured.dropped, measured.kept, measured.kept_outside_interval
            ),
            None => "not measured: no out-of-distribution probes were supplied".to_owned(),
        };
        qemicore_common::provenance::model_card::ModelCard {
            schema: qemicore_common::provenance::model_card::MODEL_CARD_SCHEMA.to_owned(),
            model_id: self.model.implementation.clone(),
            weights_hash: self.model.hash.clone(),
            runtime: self.model.runtime.clone(),
            training_data: format!(
                "{} configurations of {:?} from engine {}, records {}",
                training.count, training.dataset, training.engine, training.records_hash
            ),
            validity_domain,
            out_of_distribution,
            fallback_conditions: self.fallback.conditions.clone(),
            deterministic_default: self.fallback.deterministic_default.clone(),
            detail_schema: Some(self.schema.clone()),
        }
    }
}

fn abs_errors(samples: &[Sample]) -> (f64, f64) {
    let (mut sum, mut largest) = (0.0, 0.0_f64);
    for sample in samples {
        sum += sample.residual.abs();
        largest = largest.max(sample.residual.abs());
    }
    (sum / samples.len() as f64, largest)
}

/// Two binomial standard errors at level `p` on `n` trials.
fn tolerance(p: f64, n: usize) -> f64 {
    2.0 * (p * (1.0 - p) / n as f64).sqrt()
}

fn within_model_sigmas(residual: f64, deviation: f64) -> bool {
    residual.abs() <= MODEL_SIGMAS * deviation
}

/// Generate the card of a rung, measuring it on any probes supplied.
///
/// `in_distribution` probes should be drawn as the training records were and
/// must not be among them; `out_of_distribution` probes are configurations
/// the caller believes the rung should refuse.
///
/// # Errors
/// [`QError::InvalidInput`] for an empty probe set, a probe with a
/// non-finite reference or a malformed descriptor; [`QError::Unsupported`]
/// past [`MAX_RECORDS`] probes; and cancellation.
#[allow(clippy::too_many_lines)] // One literal: every field of the card beside what it is computed from.
pub fn build(
    ctx: &Ctx,
    rung: &LearnedRung,
    in_distribution: Option<&[Probe<'_>]>,
    out_of_distribution: Option<&[Probe<'_>]>,
) -> Result<ModelCard> {
    ctx.check_cancelled()?;
    let model = rung.model();
    let (fit, calibration) = (&model.fit, &model.calibration);
    let mut findings = Vec::new();

    if fit.jitter > 0.0 {
        findings.push(Finding::JitterEscalated { jitter: fit.jitter });
    }
    if let Some(search) = &fit.search {
        if search.length_scale_at_bound {
            findings.push(Finding::LengthScaleAtBound {
                length_scale: fit.length_scale,
            });
        }
        if search.nugget_at_upper_bound {
            findings.push(Finding::NuggetAtUpperBound { nugget: fit.nugget });
        }
    }

    let (loo_mean, loo_max) = abs_errors(&calibration.training);
    let (held_mean, held_max) = abs_errors(&calibration.held_out);
    let held_count = calibration.held_out.len();
    let covered = calibration
        .held_out
        .iter()
        .filter(|sample| calibration.covers(sample))
        .count();
    let model_sigma_coverage = calibration
        .held_out
        .iter()
        .filter(|sample| within_model_sigmas(sample.residual, sample.deviation))
        .count() as f64
        / held_count as f64;
    if model_sigma_coverage < MODEL_SIGMAS_COVERAGE - tolerance(MODEL_SIGMAS_COVERAGE, held_count) {
        findings.push(Finding::ModelVarianceUnderCovers {
            coverage: model_sigma_coverage,
            nominal: MODEL_SIGMAS_COVERAGE,
        });
    }
    if held_mean > 2.0 * loo_mean {
        findings.push(Finding::HeldOutErrorExceedsLeaveOneOut {
            ratio: held_mean / loo_mean,
        });
    }
    let half_widths = half_width_range(calibration);
    let joint_level = calibration.coverage + calibration.keep - 1.0;

    let in_distribution = in_distribution
        .map(|probes| measure_inside(ctx, rung, probes))
        .transpose()?;
    if let Some(measured) = &in_distribution {
        let observed = measured.kept_and_covered as f64 / measured.count as f64;
        if joint_level > 0.0 && observed < joint_level - tolerance(joint_level, measured.count) {
            findings.push(Finding::ProbeCoverageBelowJointLevel {
                observed,
                level: joint_level,
            });
        }
    }
    let out_of_distribution = out_of_distribution
        .map(|probes| measure_outside(ctx, rung, probes, half_widths.1))
        .transpose()?;
    if let Some(measured) = &out_of_distribution
        && measured.kept > 0
    {
        findings.push(Finding::OutOfDistributionProbesKept {
            kept: measured.kept,
            count: measured.count,
            outside_interval: measured.kept_outside_interval,
        });
    }

    let domain = &model.domain;
    Ok(ModelCard {
        schema: SCHEMA.into(),
        model: Identity {
            implementation: IMPLEMENTATION.into(),
            schema: RUNG_SCHEMA.into(),
            hash: rung.hash().into(),
            runtime: RUNTIME.into(),
            weight_count: fit.weights.len() + fit.factor.len(),
        },
        low_level: domain.low_level.clone(),
        high_level: domain.high_level.clone(),
        descriptor: model.descriptor.clone(),
        kernel: KernelCard {
            name: fit.kernel.name().into(),
            length_scale: fit.length_scale,
            nugget: fit.nugget,
            jitter: fit.jitter,
            signal_variance: fit.signal_variance,
            mean: fit.mean,
            log_marginal_likelihood: fit.log_marginal_likelihood,
            search: fit.search,
        },
        training: TrainingCard {
            dataset: domain.dataset.clone(),
            engine: domain.engine.clone(),
            system_class: domain.system_class.clone(),
            count: model.training.count,
            derivative_observations: model.training.derivative_observations,
            unused_derivative_rows: model.training.unused_derivative_rows,
            elements: model.training.elements.clone(),
            atoms: model.training.atoms,
            feature_min: model.training.feature_min.clone(),
            feature_max: model.training.feature_max.clone(),
            target: model.training.target,
            records_hash: model.training.records_hash.clone(),
            loo_mean_abs_error: loo_mean,
            loo_max_abs_error: loo_max,
        },
        split: model.split.clone(),
        calibration: CalibrationCard {
            score: calibration.score,
            count: held_count,
            records_hash: model.training.held_out_hash.clone(),
            nominal_coverage: calibration.coverage,
            bias: calibration.bias,
            quantile: calibration.quantile,
            half_width: half_widths,
            covered,
            empirical_coverage: covered as f64 / held_count as f64,
            mean_abs_error: held_mean,
            max_abs_error: held_max,
            model_sigma_coverage,
        },
        envelope: EnvelopeCard {
            statistic: STATISTIC.into(),
            rule: format!(
                "dropped when the {STATISTIC} of the fitted process at the query exceeds the \
                 ceil(keep*(n+1))-th smallest value it takes on the n held-out configurations, \
                 or when the query contains an element absent from the training set"
            ),
            keep: calibration.keep,
            threshold: calibration.threshold,
            held_out_kept: calibration
                .held_out
                .iter()
                .filter(|sample| calibration.in_distribution(sample.statistic))
                .count(),
            joint_level,
        },
        exchangeability: exchange_card(model),
        forces: model.forces.as_ref().map(force_card),
        in_distribution,
        out_of_distribution,
        fallback: Fallback {
            deterministic_default: domain.high_level.clone(),
            conditions: vec![
                "out_of_distribution: the envelope statistic exceeds its threshold".into(),
                "unseen_element: the query contains an element the training set did not".into(),
                "not_exchangeable: the nearest-neighbour p-value of the query among the held-out \
                 descriptors is at most its level (Decision::ruling)"
                    .into(),
                "interval_exceeds_target: the calibrated half-width is wider than the target"
                    .into(),
                "any error: a descriptor of another length or version, a non-finite feature, \
                 or a rung file that fails its hash, schema or replay"
                    .into(),
            ],
        },
        intended_use: format!(
            "A rung of the accuracy ladder: the total energy at {} estimated as the energy at \
             {} plus a learned correction, for configurations of the population {:?} described \
             by {}, when the calibrated half-width meets the caller's target. The interval is \
             the rung's error against {}, at marginal coverage {} over configurations \
             exchangeable with the held-out records.",
            domain.high_level,
            domain.low_level,
            domain.system_class,
            model.descriptor,
            domain.high_level,
            calibration.coverage,
        ),
        out_of_scope: vec![
            format!(
                "Accuracy against anything better than {}: the rung inherits that level's \
                 error, which is a separate term.",
                domain.high_level
            ),
            "Coverage for one particular molecule, or for jobs that are not exchangeable with \
             the held-out records (another chemical class, related geometries split between \
             training and held-out sets, records selected after their errors were seen)."
                .into(),
            "Elements, atom counts or descriptor ranges outside those listed under training."
                .into(),
            if model.forces.is_some() {
                "Properties other than the total-energy correction and its nuclear gradient; \
                 extensivity across molecule sizes is not built into the kernel."
                    .into()
            } else {
                "Forces with an interval: the gradient of the correction is available, but no \
                 held-out gradients were measured, so it carries none. Properties other than \
                 the correction; extensivity across molecule sizes."
                    .into()
            },
            "Use as the uncertainty of the model's own posterior variance, which is reported \
             for inspection only."
                .into(),
        ],
        known_failure_modes: findings,
    })
}

fn force_card(forces: &ForceCalibration) -> ForceCard {
    let (mut sum, mut largest, mut component) = (0.0, 0.0_f64, 0.0_f64);
    for sample in &forces.samples {
        sum += sample.error;
        largest = largest.max(sample.error);
        component = component.max(sample.largest_component);
    }
    ForceCard {
        quantity: FORCE_QUANTITY.into(),
        count: forces.samples.len(),
        nominal_coverage: forces.coverage,
        radius: forces.radius,
        mean_error: sum / forces.samples.len() as f64,
        max_error: largest,
        max_component_error: component,
    }
}

fn exchange_card(model: &super::rung::Model) -> ExchangeCard {
    let calibration = &model.calibration;
    let (descriptor_test, descriptor_level, joint_level) = match &model.exchange {
        Some(reference) => (
            format!(
                "{EXCHANGE_TEST}: in the bag of the {} held-out descriptors and the query, each \
                 scored by its Euclidean distance to its nearest other member; not exchangeable \
                 when the share of members scoring at least the query's is at most the level",
                calibration.held_out.len()
            ),
            Some(reference.level),
            calibration.coverage - 2.0 * (1.0 - calibration.keep),
        ),
        None => (
            "not run: the rung stores no held-out descriptors".into(),
            None,
            calibration.coverage + calibration.keep - 1.0,
        ),
    };
    ExchangeCard {
        envelope_test: format!(
            "the envelope is the conformal rank test of the {STATISTIC} among the held-out \
             values: p = (1 + #{{v_i >= v_q}})/(n + 1), dropping exactly when p <= m/(n + 1), \
             m the number of held-out values at or above the threshold"
        ),
        descriptor_test,
        descriptor_level,
        joint_level,
        meaning: "a query that passes was not distinguished from the held-out records by these \
                  tests; exchangeability is not thereby established, and a shift in the \
                  correction at an unchanged descriptor is invisible to them"
            .into(),
    }
}

/// Smallest and largest half-width over the held-out set.
fn half_width_range(calibration: &Calibration) -> (f64, f64) {
    let mut range = (f64::INFINITY, 0.0_f64);
    for sample in &calibration.held_out {
        let half_width = calibration.half_width(sample.deviation);
        range = (range.0.min(half_width), range.1.max(half_width));
    }
    range
}

fn check_probes(probes: &[Probe<'_>]) -> Result<()> {
    if probes.is_empty() {
        return Err(invalid("probes", "an empty probe set measures nothing"));
    }
    if probes.len() > MAX_RECORDS {
        return Err(too_large(format!(
            "{} probes; the ceiling is {MAX_RECORDS}",
            probes.len()
        )));
    }
    if probes.iter().any(|probe| !probe.reference.is_finite()) {
        return Err(invalid("probes", "a probe with a non-finite reference"));
    }
    Ok(())
}

fn measure_inside(ctx: &Ctx, rung: &LearnedRung, probes: &[Probe<'_>]) -> Result<InDistribution> {
    check_probes(probes)?;
    let fit = &rung.model().fit;
    let (mut kept, mut kept_and_covered, mut within) = (0, 0, 0);
    let (mut sum, mut largest) = (0.0, 0.0_f64);
    for probe in probes {
        ctx.check_cancelled()?;
        let prediction = fit.predict(probe.features)?;
        within += usize::from(within_model_sigmas(
            prediction.mean - probe.reference,
            prediction.deviation,
        ));
        if let Verdict::Eligible(correction) = rung.predict(probe.features)? {
            kept += 1;
            let error = (correction.correction - probe.reference).abs();
            sum += error;
            largest = largest.max(error);
            kept_and_covered += usize::from(error <= correction.half_width);
        }
    }
    Ok(InDistribution {
        count: probes.len(),
        kept,
        kept_and_covered,
        mean_abs_error: if kept == 0 { 0.0 } else { sum / kept as f64 },
        max_abs_error: largest,
        model_sigma_coverage: within as f64 / probes.len() as f64,
    })
}

fn measure_outside(
    ctx: &Ctx,
    rung: &LearnedRung,
    probes: &[Probe<'_>],
    largest_half_width: f64,
) -> Result<OutOfDistribution> {
    check_probes(probes)?;
    let model = rung.model();
    let (mut dropped, mut beyond, mut kept, mut outside) = (0, 0, 0, 0);
    let mut sum = 0.0;
    for probe in probes {
        ctx.check_cancelled()?;
        match rung.predict(probe.features)? {
            Verdict::Eligible(correction) => {
                kept += 1;
                outside += usize::from(
                    (correction.correction - probe.reference).abs() > correction.half_width,
                );
            }
            Verdict::Dropped(DropReason::OutOfDistribution { .. }) => {
                // What the model would have answered had it not been dropped.
                let prediction = model.fit.predict(probe.features)?;
                let centre = model
                    .calibration
                    .centre(prediction.mean, prediction.deviation);
                let error = (centre - probe.reference).abs();
                dropped += 1;
                sum += error;
                beyond += usize::from(error > largest_half_width);
            }
            Verdict::Dropped(_) => {
                return Err(QError::Internal {
                    location: "learned::model_card".into(),
                    message: "a query without a target or elements was dropped for one".into(),
                });
            }
        }
    }
    Ok(OutOfDistribution {
        count: probes.len(),
        dropped,
        dropped_mean_abs_error: if dropped == 0 {
            0.0
        } else {
            sum / dropped as f64
        },
        dropped_beyond_interval: beyond,
        kept,
        kept_outside_interval: outside,
    })
}
