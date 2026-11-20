//! The interval and the envelope of a learned rung, both from held-out data.
//!
//! # The interval
//!
//! A fitted process ([`super::gp`]) reports a variance, and that variance is
//! not used as the uncertainty. It is the spread of functions drawn from the
//! kernel that agree with the training data: a statement about the model,
//! exact when the truth is such a draw and too narrow when it is not, with
//! nothing in the fit to say which. The interval reported here is measured
//! instead, on configurations the fit never saw, by the crate's existing
//! split-conformal estimator ([`SplitEstimator`]), which is called and not
//! reimplemented:
//!
//! * its **training** sample is the fit's leave-one-configuration-out errors,
//!   whose median it takes as a bias. Any function of the training data alone
//!   is admissible there; the leave-one-out errors are the one that estimates
//!   what the model does on a point it has not seen;
//! * its **calibration** sample is the held-out errors, predicted minus
//!   reference, whose `⌈c(n+1)⌉`-th smallest distance from that bias is the
//!   half-width at coverage `c`.
//!
//! With [`Score::Normalised`] both samples are divided by the model's
//! predictive deviation at each point, so the half-width at a query is the
//! quantile times the deviation there: wider where the model says it knows
//! less. The model's variance then sets the *shape* of the interval and the
//! held-out data its size.
//!
//! # The guarantee, exactly
//!
//! As [`crate::estimator::split`] states it: the coverage is **marginal**. If
//! the held-out configurations and a new one are exchangeable given the
//! training set, the new configuration's error lies within the half-width of
//! the bias with probability at least `c`, over the draw of the held-out set
//! and the new point together. With `n` held-out configurations the level
//! used is the order statistic `⌈c(n+1)⌉` of `n`, computed exactly on the
//! binary value of `c`, and a set too small to have that order statistic is
//! refused. It is not a statement about any one molecule, and nothing here
//! establishes exchangeability: related geometries split across the two
//! sets, a held-out set chosen after looking at errors, and a job unlike the
//! records all void it.
//!
//! # The envelope
//!
//! The out-of-distribution statistic is the fit's
//! [`variance_fraction`](super::gp::Prediction::variance_fraction): the share
//! of the prior variance the training set leaves unexplained at a point. It
//! is zero at a training configuration, approaches one far from all of them,
//! and depends on the descriptor alone, so it can be evaluated before
//! anything is computed for a job. Its threshold is not chosen by hand: it is
//! the `⌈q(n+1)⌉`-th smallest value the statistic takes on the held-out set,
//! from the same estimator, whose bias is pinned to zero by a single zero
//! observation so that its score is the statistic itself. An exchangeable new
//! configuration therefore passes with probability at least `q`
//! ([`Settings::keep`]), and one that does not pass gets no interval.
//!
//! Both events together, passing and being covered, have probability at
//! least `c + q − 1` by the union bound. Coverage *among* the configurations
//! that pass is not separately guaranteed.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::EstimatorRecord;
use qemicore_common::{QError, Result};
use serde::{Deserialize, Serialize};

use super::gp::Fit;
use super::{MAX_RECORDS, invalid, text, too_large};
use crate::estimator::split::{Observation, Source, SplitEstimator};
use crate::estimator::{self, ResidualUnits};

/// Method name the interval's estimator request carries.
pub const METHOD: &str = "DELTA-GP";
/// Quantity the interval is about.
pub const QUANTITY: &str = "total-energy correction E_high - E_low";
/// Quantity the envelope threshold is about.
pub const STATISTIC: &str = "unexplained prior-variance fraction";
/// Identity of the zero observation that pins the envelope estimator's bias.
pub const ORIGIN: &str = "learned:envelope-origin";
/// Default nominal coverage of the interval.
pub const COVERAGE: f64 = 0.90;
/// Default probability with which an exchangeable configuration is kept.
pub const KEEP: f64 = 0.95;

/// What the held-out errors are measured in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Score {
    /// The error itself, in Hartree: one half-width everywhere.
    Absolute,
    /// The error over the model's predictive deviation: a half-width that
    /// scales with the deviation at the query.
    Normalised,
}

/// Where the records came from and what they compare: the population the
/// interval is a statement about. Assertions of the caller, not checked.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Domain {
    /// Name of the record set.
    pub dataset: String,
    /// Version of the engine that produced the energies.
    pub engine: String,
    /// The cheap level the rung corrects, e.g. `HF/cc-pVDZ`.
    pub low_level: String,
    /// The expensive level it corrects towards: the deterministic rung that
    /// runs when this one is dropped.
    pub high_level: String,
    /// The population the records were drawn from, as the caller declares it.
    pub system_class: String,
}

impl Domain {
    /// Refuse empty or oversized text.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] naming the field.
    pub fn validate(&self) -> Result<()> {
        text("domain.dataset", &self.dataset)?;
        text("domain.engine", &self.engine)?;
        text("domain.low_level", &self.low_level)?;
        text("domain.high_level", &self.high_level)?;
        text("domain.system_class", &self.system_class)
    }

    /// The basis slot of the estimator request: the pair of levels.
    #[must_use]
    pub fn levels(&self) -> String {
        format!("{} -> {}", self.low_level, self.high_level)
    }
}

/// What to calibrate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    /// Nominal coverage `c` of the interval, in `(0, 1)`.
    pub coverage: f64,
    /// Probability `q` with which an exchangeable configuration is kept.
    pub keep: f64,
    /// The conformity score.
    pub score: Score,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            coverage: COVERAGE,
            keep: KEEP,
            score: Score::Absolute,
        }
    }
}

/// One held-out configuration.
#[derive(Debug, Clone, Copy)]
pub struct Held<'a> {
    /// Its identity, distinct from every other record's.
    pub id: &'a str,
    /// Its descriptor.
    pub features: &'a [f64],
    /// The reference value of the learned quantity, in Hartree.
    pub reference: f64,
}

/// What was measured at one configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sample {
    /// The record's identity.
    pub id: String,
    /// Predicted minus reference, in Hartree. For a training record the
    /// prediction is the leave-one-configuration-out one.
    pub residual: f64,
    /// The model's predictive deviation there, in Hartree.
    pub deviation: f64,
    /// The envelope statistic there. Zero for a training record, where it is
    /// not used.
    pub statistic: f64,
}

/// The measured interval and envelope, with the samples they replay from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Calibration {
    /// The conformity score.
    pub score: Score,
    /// Nominal coverage of the interval.
    pub coverage: f64,
    /// Probability with which an exchangeable configuration is kept.
    pub keep: f64,
    /// The training-only bias: median leave-one-out score, predicted minus
    /// reference, in the score's unit.
    pub bias: f64,
    /// The held-out score quantile, in the score's unit: a half-width in
    /// Hartree, or a multiple of the predictive deviation.
    pub quantile: f64,
    /// The envelope threshold on the unexplained-variance fraction.
    pub threshold: f64,
    /// Leave-one-out samples of the training configurations.
    pub training: Vec<Sample>,
    /// Samples of the held-out configurations.
    pub held_out: Vec<Sample>,
    /// The estimator call that produced the interval.
    pub interval_record: EstimatorRecord,
    /// The estimator call that produced the threshold.
    pub threshold_record: EstimatorRecord,
}

impl Calibration {
    /// The centre of the interval at a query: the model's mean less the bias.
    #[must_use]
    pub fn centre(&self, mean: f64, deviation: f64) -> f64 {
        match self.score {
            Score::Absolute => mean - self.bias,
            Score::Normalised => mean - self.bias * deviation,
        }
    }

    /// The half-width of the interval at a query, in Hartree.
    #[must_use]
    pub fn half_width(&self, deviation: f64) -> f64 {
        match self.score {
            Score::Absolute => self.quantile,
            Score::Normalised => self.quantile * deviation,
        }
    }

    /// Whether a statistic lies inside the envelope.
    #[must_use]
    pub fn in_distribution(&self, statistic: f64) -> bool {
        statistic <= self.threshold
    }

    /// Whether the interval at a sample contains its reference.
    #[must_use]
    pub fn covers(&self, sample: &Sample) -> bool {
        // `residual` is predicted minus reference, so the reference lies
        // `residual − (mean − centre)` below the centre.
        let offset = match self.score {
            Score::Absolute => sample.residual - self.bias,
            Score::Normalised => sample.residual - self.bias * sample.deviation,
        };
        offset.abs() <= self.half_width(sample.deviation)
    }

    /// Recompute the bias, quantile and threshold from the stored samples and
    /// require every one of them, and both estimator records, to be bit for
    /// bit what is stored.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when the stored figures are not what the
    /// samples give, and whatever the estimator refuses.
    pub fn replay(&self, ctx: &Ctx, domain: &Domain) -> Result<()> {
        let settings = Settings {
            coverage: self.coverage,
            keep: self.keep,
            score: self.score,
        };
        let replayed = measure(
            ctx,
            domain,
            &settings,
            self.training.clone(),
            self.held_out.clone(),
        )?;
        if replayed.bias.to_bits() != self.bias.to_bits()
            || replayed.quantile.to_bits() != self.quantile.to_bits()
            || replayed.threshold.to_bits() != self.threshold.to_bits()
            || replayed.interval_record != self.interval_record
            || replayed.threshold_record != self.threshold_record
        {
            return Err(invalid(
                "calibration",
                "the stored bias, quantile, threshold or estimator records are not what the \
                 stored samples give",
            ));
        }
        Ok(())
    }
}

/// Measure the interval and the envelope of a fit on held-out configurations.
///
/// `training_ids` name the fit's configurations, in the fit's order.
///
/// # Errors
/// [`QError::InvalidInput`] for mismatched or repeated identities, a
/// non-finite reference, a held-out configuration with zero predictive
/// deviation under [`Score::Normalised`], malformed settings, and **a
/// held-out set too small for the coverage or for the keep probability**,
/// which the estimator refuses by its own rule; [`QError::Unsupported`] past
/// [`MAX_RECORDS`]; and the context's memory and cancellation refusals.
pub fn run(
    ctx: &Ctx,
    fit: &Fit,
    domain: &Domain,
    training_ids: &[&str],
    held: &[Held<'_>],
    settings: &Settings,
) -> Result<Calibration> {
    ctx.check_cancelled()?;
    domain.validate()?;
    if training_ids.len() != fit.points() {
        return Err(invalid(
            "training_ids",
            format!(
                "{} identities for a fit of {} configurations",
                training_ids.len(),
                fit.points()
            ),
        ));
    }
    if held.is_empty() {
        return Err(invalid(
            "held_out",
            "no held-out configurations: an interval cannot be measured on the data the \
             model was fitted to",
        ));
    }
    if held.len() > MAX_RECORDS {
        return Err(too_large(format!(
            "{} held-out configurations; the ceiling is {MAX_RECORDS}",
            held.len()
        )));
    }
    let training = training_ids
        .iter()
        .enumerate()
        .map(|(index, id)| Sample {
            id: (*id).to_string(),
            residual: fit.loo_residuals[index],
            deviation: fit.loo_deviations[index],
            statistic: 0.0,
        })
        .collect();
    let mut held_out = Vec::with_capacity(held.len());
    for record in held {
        ctx.check_cancelled()?;
        if !record.reference.is_finite() {
            return Err(invalid(
                "held_out",
                format!(
                    "record {:?} has a non-finite reference; a failed calculation cannot \
                     calibrate, and dropping it would bias the interval towards the systems \
                     that worked",
                    record.id
                ),
            ));
        }
        let prediction = fit.predict(record.features)?;
        held_out.push(Sample {
            id: record.id.to_string(),
            residual: prediction.mean - record.reference,
            deviation: prediction.deviation,
            statistic: prediction.variance_fraction,
        });
    }
    measure(ctx, domain, settings, training, held_out)
}

/// Say which level the estimator refused and on how many records. The
/// refusal itself, and the rule behind it, are the estimator's.
fn unsupported_level(error: QError, held_out: usize, name: &str, level: f64) -> QError {
    match error {
        QError::InvalidInput { message, .. } => invalid(
            "calibration",
            format!(
                "{held_out} held-out configurations at {name} = {level}: {message}. The \
                 ceil(level*(n+1))-th smallest of n scores must exist; hold out more records \
                 or ask for a lower level"
            ),
        ),
        other => other,
    }
}

/// Samples paired with the numbers the estimator is to rank.
fn observations<'a>(samples: &'a [Sample], values: &[f64]) -> Vec<Observation<'a>> {
    samples
        .iter()
        .zip(values)
        .map(|(sample, &residual)| Observation {
            id: &sample.id,
            residual,
        })
        .collect()
}

/// The estimator calls, shared by [`run`] and [`Calibration::replay`].
fn measure(
    ctx: &Ctx,
    domain: &Domain,
    settings: &Settings,
    training: Vec<Sample>,
    held_out: Vec<Sample>,
) -> Result<Calibration> {
    let score = |sample: &Sample| -> Result<f64> {
        let value = match settings.score {
            Score::Absolute => sample.residual,
            Score::Normalised => sample.residual / sample.deviation,
        };
        if !(value.is_finite() && sample.statistic.is_finite()) {
            return Err(invalid(
                "calibration",
                format!(
                    "record {:?} has no finite score: residual {:e} over a predictive \
                     deviation of {:e}",
                    sample.id, sample.residual, sample.deviation
                ),
            ));
        }
        Ok(value)
    };
    let scored = |samples: &[Sample]| -> Result<Vec<f64>> { samples.iter().map(score).collect() };
    let (training_scores, held_scores) = (scored(&training)?, scored(&held_out)?);
    let levels = domain.levels();

    let interval_training = observations(&training, &training_scores);
    let interval_held = observations(&held_out, &held_scores);
    let interval = SplitEstimator::new(
        ctx,
        Source {
            training: &interval_training,
            calibration: &interval_held,
            dataset: &domain.dataset,
            engine: &domain.engine,
            method: METHOD,
            basis: &levels,
            reference: &domain.high_level,
            quantity: QUANTITY,
            system_class: &domain.system_class,
            units: match settings.score {
                Score::Absolute => ResidualUnits::Hartree,
                Score::Normalised => ResidualUnits::Dimensionless,
            },
        },
    )?;
    let interval = estimator::estimate(ctx, &interval, &interval.request(settings.coverage))
        .map_err(|error| unsupported_level(error, held_out.len(), "coverage", settings.coverage))?;

    // The envelope: the same estimator with its bias pinned to zero, so its
    // score is the statistic itself.
    let statistics: Vec<f64> = held_out.iter().map(|sample| sample.statistic).collect();
    let origin = [Observation {
        id: ORIGIN,
        residual: 0.0,
    }];
    let envelope_held = observations(&held_out, &statistics);
    let envelope = SplitEstimator::new(
        ctx,
        Source {
            training: &origin,
            calibration: &envelope_held,
            dataset: &domain.dataset,
            engine: &domain.engine,
            method: METHOD,
            basis: &levels,
            reference: &domain.high_level,
            quantity: STATISTIC,
            system_class: &domain.system_class,
            units: ResidualUnits::Dimensionless,
        },
    )?;
    let envelope = estimator::estimate(ctx, &envelope, &envelope.request(settings.keep))
        .map_err(|error| unsupported_level(error, held_out.len(), "keep", settings.keep))?;
    if envelope.prediction().median != 0.0 {
        return Err(QError::Internal {
            location: "learned::calibrate".into(),
            message: "the envelope estimator's bias is not pinned to zero".into(),
        });
    }

    Ok(Calibration {
        score: settings.score,
        coverage: settings.coverage,
        keep: settings.keep,
        bias: interval.prediction().median,
        quantile: interval.prediction().half_width,
        threshold: envelope.prediction().half_width,
        interval_record: interval.record().clone(),
        threshold_record: envelope.record().clone(),
        training,
        held_out,
    })
}
