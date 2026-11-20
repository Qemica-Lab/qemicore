//! The learned rung as the accuracy contract sees it.
//!
//! # The never-worse rule, as a type
//!
//! A [`LearnedRung`] answers a query with a [`Verdict`], and a verdict is one
//! of two things. [`Verdict::Eligible`] carries a correction and its
//! calibrated interval. [`Verdict::Dropped`] carries a reason and **no
//! number the caller could mistake for a result**: a configuration outside
//! the envelope has no interval, an element the training set never contained
//! has no interval, and a rung whose interval is wider than the target was
//! not good enough to be chosen. In each case the contract's deterministic
//! ladder runs, which is what it would have done had the rung not existed.
//! A learned rung can therefore make a job cheaper and cannot make its
//! answer worse than the deterministic one, to the extent the interval's
//! premise holds ([`super::calibrate`]); it is "chosen by the contract when
//! its calibrated interval meets the target, and never chosen otherwise".
//!
//! A malformed query is neither: a descriptor of the wrong length is an
//! error, not a drop, because it means the caller is using another
//! descriptor and nothing the rung says about it is meaningful.
//!
//! Every [`Decision`] also carries the exchangeability tests of
//! [`super::exchange`], whatever its verdict, and [`Decision::ruling`] is the
//! rule over all of them: the verdict's drops, and a [`Ruling::NotExchangeable`]
//! drop when the query is far from every held-out record. The verdict keeps
//! its earlier meaning so that existing callers read what they read before;
//! a caller that acts on a decision should act on its ruling.
//! [`LearnedRung::force`] answers under the ruling with the nuclear gradient
//! of the correction ([`super::forces`]).
//!
//! # The file
//!
//! [`LearnedRung::to_json`] writes `{schema, hash, model}`. The floats are
//! written by the workspace's `serde_json`, which is configured to round-trip
//! them exactly, so a rung read back predicts bit for bit what it predicted
//! before it was written. `hash` is the blake3 content hash of `model` under
//! [`SCHEMA`]. [`LearnedRung::from_json`] refuses a file whose schema is not
//! this one, whose hash is not the hash of its content, whose descriptor is
//! not the one the caller is about to supply, whose arrays are inconsistent,
//! or whose stored interval and threshold are not what its stored samples
//! give ([`super::calibrate::Calibration::replay`]).
//!
//! The hash is an identity, not a signature: it detects corruption and
//! accidental edits and names the model in a run's provenance. It does not
//! authenticate who trained the model.
//!
//! The Cholesky factor is stored, not recomputed on load. The file is then
//! quadratic in the number of observations ([`MAX_JSON_BYTES`] bounds it),
//! and in exchange a prediction uses only stored numbers and kernel
//! evaluations at the query.

use qemicore_common::ctx::Ctx;
use qemicore_common::hash::content_hash;
use qemicore_common::schema::error_term::{
    CalibrationInfo, CalibrationStatus, ConfidenceBasis, ErrorTerm, TermKind,
};
use qemicore_common::{QError, Result};
use qemicore_tensor::workspace::Reservation;
use serde::{Deserialize, Serialize};

use super::calibrate::{Calibration, Domain, METHOD, QUANTITY};
use super::descriptor::Contract;
use super::exchange::{self, Exchangeability, Prepared, Reference};
use super::forces::{self, ForceCalibration, ForceInterval};
use super::gp::Fit;
use super::{MAX_RECORDS, invalid};

/// Schema of a rung file; hashed with its content.
pub const SCHEMA: &str = "learned-rung/1";
/// Version of the model class and of everything that decides a prediction.
pub const IMPLEMENTATION: &str = "native-delta-gp/1";
/// Largest rung file read.
pub const MAX_JSON_BYTES: usize = 96 << 20;

/// What the training set covered.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Summary {
    /// Configurations the model was fitted to.
    pub count: usize,
    /// Derivative observations it was fitted to.
    pub derivative_observations: usize,
    /// Gradient components supplied but not used, because their Jacobian row
    /// was zero to within [`super::train::DIRECTION_FLOOR`] of the largest:
    /// they observe nothing about a function of the descriptor.
    pub unused_derivative_rows: usize,
    /// Atomic numbers present in the training configurations, ascending.
    pub elements: Vec<u8>,
    /// Smallest and largest atom count.
    pub atoms: (usize, usize),
    /// Smallest value of each feature.
    pub feature_min: Vec<f64>,
    /// Largest value of each feature.
    pub feature_max: Vec<f64>,
    /// Smallest and largest learned correction, in Hartree.
    pub target: (f64, f64),
    /// Content hash over the training records' own hashes.
    pub records_hash: String,
    /// Content hash over the held-out records' own hashes.
    pub held_out_hash: String,
}

/// How the records were divided.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Split {
    /// The seed mixed into every record's ordering key.
    pub seed: u64,
    /// The fraction of records held out.
    pub held_out_fraction: f64,
    /// The rule, by name and version.
    pub rule: String,
}

/// Everything a rung is. Its content hash is the rung's identity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    /// [`IMPLEMENTATION`].
    pub implementation: String,
    /// The levels compared and the population declared.
    pub domain: Domain,
    /// The descriptor the features must come from.
    pub descriptor: Contract,
    /// The fitted process: kernel, hyperparameters and weights.
    pub fit: Fit,
    /// What the training set covered.
    pub training: Summary,
    /// The measured interval and envelope.
    pub calibration: Calibration,
    /// How training and held-out records were separated.
    pub split: Split,
    /// The force interval, measured when every held-out record carried
    /// gradients. Absent from files written without one, whose content and
    /// hash are then what they were before forces existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forces: Option<ForceCalibration>,
    /// The held-out descriptors of the descriptor-space exchangeability
    /// test ([`super::exchange`]). Absent, the test is not run and only the
    /// envelope's p-value is reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exchange: Option<Reference>,
}

/// A query.
#[derive(Debug, Clone, Copy)]
pub struct Query<'a> {
    /// The descriptor of the configuration.
    pub features: &'a [f64],
    /// Atomic numbers present in it, when the caller knows them. An element
    /// the training set never contained drops the rung before the kernel is
    /// consulted.
    pub elements: Option<&'a [u8]>,
    /// The half-width the caller needs, in Hartree. `None` asks only whether
    /// the configuration is inside the envelope.
    pub target: Option<f64>,
}

/// A correction with its calibrated interval.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Correction {
    /// The correction to add to the low-level energy, in Hartree: the
    /// model's mean less the calibration's bias. The centre of the interval.
    pub correction: f64,
    /// Calibrated half-width, in Hartree.
    pub half_width: f64,
    /// Lower end of the interval on the correction.
    pub lower: f64,
    /// Upper end of the interval on the correction.
    pub upper: f64,
    /// Nominal marginal coverage of the interval.
    pub coverage: f64,
    /// Always [`ConfidenceBasis::Calibrated`]: measured on held-out data.
    pub basis: ConfidenceBasis,
    /// The envelope statistic at the query.
    pub statistic: f64,
    /// The model's posterior mean, before the bias.
    pub model_mean: f64,
    /// The model's own predictive deviation. Model-conditional, reported for
    /// inspection, and not the uncertainty.
    pub model_deviation: f64,
    /// The exchangeability tests at the query ([`super::exchange`]).
    pub exchangeability: Exchangeability,
}

/// Why a rung was not used.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case", deny_unknown_fields)]
pub enum DropReason {
    /// The configuration lies outside the envelope the held-out set defines.
    OutOfDistribution {
        /// The unexplained-variance fraction at the query.
        statistic: f64,
        /// The threshold it exceeded.
        threshold: f64,
    },
    /// The configuration contains an element no training record contained.
    UnseenElement {
        /// Its atomic number.
        atomic_number: u8,
    },
    /// The configuration is inside the envelope and the interval is wider
    /// than the target.
    IntervalExceedsTarget {
        /// The calibrated half-width, in Hartree.
        half_width: f64,
        /// The target it exceeded, in Hartree.
        target: f64,
    },
}

/// The answer to a query.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// Inside the envelope, and within the target when one was given.
    Eligible(Correction),
    /// Not used. There is no interval: the deterministic rung runs.
    Dropped(DropReason),
}

impl Verdict {
    /// The correction, when the rung is eligible.
    #[must_use]
    pub fn correction(&self) -> Option<&Correction> {
        match self {
            Self::Eligible(correction) => Some(correction),
            Self::Dropped(_) => None,
        }
    }

    /// Whether the rung was dropped as out of distribution, on either
    /// ground: the envelope or an unseen element.
    #[must_use]
    pub fn is_out_of_distribution(&self) -> bool {
        matches!(
            self,
            Self::Dropped(DropReason::OutOfDistribution { .. } | DropReason::UnseenElement { .. })
        )
    }
}

/// A verdict with what produced it: the record of a model decision
/// ("every AI decision logged with model ID + inputs").
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Decision {
    /// [`IMPLEMENTATION`].
    pub implementation: String,
    /// Content hash of the rung.
    pub model_hash: String,
    /// The descriptor the query was read as.
    pub descriptor: Contract,
    /// Content hash of the query's features and elements.
    pub input_hash: String,
    /// The target asked for, in Hartree.
    pub target: Option<f64>,
    /// The deterministic level that runs when the verdict is a drop.
    pub fallback: String,
    /// The answer of the envelope, element and target rules.
    pub verdict: Verdict,
    /// The exchangeability tests at the query, reported whatever the
    /// verdict.
    pub exchangeability: Exchangeability,
}

/// What the never-worse rule makes of a [`Decision`]: the verdict's rules
/// and both exchangeability tests together.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ruling {
    /// Use the correction and its interval.
    Use(Correction),
    /// Not used, for one of the verdict's reasons.
    Dropped(DropReason),
    /// Inside the envelope, but the descriptor-space test declares the query
    /// not exchangeable with the held-out records: the interval would be a
    /// statement about other configurations. The deterministic rung runs.
    NotExchangeable {
        /// The nearest-neighbour p-value.
        p_value: f64,
        /// The level it did not exceed.
        level: f64,
        /// Distance to the nearest held-out descriptor.
        nearest_distance: f64,
    },
}

impl Ruling {
    /// The correction, when the rung is used.
    #[must_use]
    pub fn correction(&self) -> Option<&Correction> {
        match self {
            Self::Use(correction) => Some(correction),
            _ => None,
        }
    }
}

impl Decision {
    /// The never-worse rule over every test: an element the training set
    /// never held and the envelope drop first, then the descriptor-space
    /// exchangeability test, then the target. [`Decision::verdict`] alone
    /// omits the second, which is why a caller that acts on a decision acts
    /// on this.
    #[must_use]
    pub fn ruling(&self) -> Ruling {
        match self.verdict {
            Verdict::Dropped(
                reason @ (DropReason::OutOfDistribution { .. } | DropReason::UnseenElement { .. }),
            ) => Ruling::Dropped(reason),
            _ if !self.exchangeability.descriptor_passes() => Ruling::NotExchangeable {
                p_value: self.exchangeability.descriptor_p_value.unwrap_or(0.0),
                level: self.exchangeability.descriptor_level.unwrap_or(0.0),
                nearest_distance: self.exchangeability.nearest_distance.unwrap_or(0.0),
            },
            Verdict::Dropped(reason) => Ruling::Dropped(reason),
            Verdict::Eligible(correction) => Ruling::Use(correction),
        }
    }
}

/// A force query's answer.
#[derive(Debug, Clone, PartialEq)]
pub struct ForceAnswer {
    /// The decision on the energy correction, which the force follows.
    pub decision: Decision,
    /// The rule applied to it.
    pub ruling: Ruling,
    /// `∂Δ̂/∂R`, Hartree per Bohr, one entry per Jacobian row, when the rung
    /// is used. `None` otherwise: the deterministic level's own gradient is
    /// the answer, and no learned slope is offered beside it.
    pub gradient: Option<Vec<f64>>,
    /// The interval on that gradient, when the rung is used.
    pub interval: Option<ForceInterval>,
}

/// A fitted, calibrated, content-hashed Δ-correction.
#[derive(Debug, Clone, PartialEq)]
pub struct LearnedRung {
    model: Model,
    hash: String,
    prepared: Option<Prepared>,
}

#[derive(Serialize)]
struct FileOut<'a> {
    schema: &'a str,
    hash: &'a str,
    model: &'a Model,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FileIn {
    schema: String,
    hash: String,
    model: Model,
}

impl LearnedRung {
    /// Check a model for internal consistency, replay its calibration and
    /// take its content hash.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] naming the first inconsistency,
    /// [`QError::Unsupported`] past a ceiling, and the context's refusals.
    pub fn new(ctx: &Ctx, model: Model) -> Result<Self> {
        ctx.check_cancelled()?;
        let prepared = validate(ctx, &model)?;
        let hash = identity(ctx, &model)?;
        Ok(Self {
            model,
            hash,
            prepared,
        })
    }

    /// The model.
    #[must_use]
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// The content hash: the rung's identity in a run's provenance.
    #[must_use]
    pub fn hash(&self) -> &str {
        &self.hash
    }

    /// Serialise as `{schema, hash, model}`.
    ///
    /// # Errors
    /// [`QError::Internal`] if serialisation fails.
    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string(&FileOut {
            schema: SCHEMA,
            hash: &self.hash,
            model: &self.model,
        })
        .map_err(|error| QError::Internal {
            location: "learned::rung::to_json".into(),
            message: error.to_string(),
        })
    }

    /// Read a rung, for use with the descriptor `expected`.
    ///
    /// # Errors
    /// [`QError::Unsupported`] for a file over [`MAX_JSON_BYTES`];
    /// [`QError::InvalidInput`] for text that does not parse, a schema or
    /// implementation that is not this one, a hash that is not the hash of
    /// the content, a descriptor that is not `expected`, or content that is
    /// inconsistent or does not replay; and the context's memory and
    /// cancellation refusals.
    pub fn from_json(ctx: &Ctx, text: &str, expected: &Contract) -> Result<Self> {
        ctx.check_cancelled()?;
        if text.len() > MAX_JSON_BYTES {
            return Err(QError::Unsupported {
                what: format!(
                    "a rung file of {} bytes; the ceiling is {MAX_JSON_BYTES}",
                    text.len()
                ),
                hint: None,
            });
        }
        // The parsed model while it is being built: a few times the text.
        let _memory = Reservation::new(ctx, 4 * text.len() as u64 + (1 << 20))?;
        let file: FileIn = serde_json::from_str(text)
            .map_err(|error| invalid("rung", format!("not a rung file: {error}")))?;
        if file.schema != SCHEMA {
            return Err(invalid(
                "rung.schema",
                format!("schema {:?}; this build reads {SCHEMA:?}", file.schema),
            ));
        }
        if &file.model.descriptor != expected {
            return Err(invalid(
                "rung.descriptor",
                format!(
                    "the rung was trained on {}, and the caller supplies {expected}; a model \
                     evaluated on another descriptor has no meaning",
                    file.model.descriptor
                ),
            ));
        }
        // Shapes before the hash, so that the hasher is never handed arrays
        // of a size nothing has bounded; the hash before anything else is
        // believed, so that a damaged file is reported as damaged.
        file.model.fit.validate()?;
        let hash = identity(ctx, &file.model)?;
        if hash != file.hash {
            return Err(invalid(
                "rung.hash",
                format!(
                    "the file records hash {} and its content hashes to {hash}: the file was \
                     altered or damaged after it was written",
                    file.hash
                ),
            ));
        }
        let prepared = validate(ctx, &file.model)?;
        Ok(Self {
            model: file.model,
            hash,
            prepared,
        })
    }

    /// Whether the configuration is inside the envelope, and its correction
    /// and interval if so.
    ///
    /// # Errors
    /// As [`LearnedRung::decide`].
    pub fn predict(&self, features: &[f64]) -> Result<Verdict> {
        self.verdict(&Query {
            features,
            elements: None,
            target: None,
        })
    }

    /// The rule the contract applies: eligible only if the configuration is
    /// inside the envelope **and** the calibrated half-width is at most
    /// `target`, in Hartree.
    ///
    /// # Errors
    /// As [`LearnedRung::decide`].
    pub fn eligible(&self, features: &[f64], target: f64) -> Result<Verdict> {
        self.verdict(&Query {
            features,
            elements: None,
            target: Some(target),
        })
    }

    /// Answer a query and record what answered it.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a descriptor of the wrong length or with
    /// a non-finite entry, and for a target that is not positive and finite.
    pub fn decide(&self, query: &Query<'_>) -> Result<Decision> {
        let (verdict, exchangeability) = self.evaluate(query)?;
        let input_hash =
            content_hash(&(query.features, query.elements), "learned-rung-input/1")?.to_hex();
        Ok(Decision {
            implementation: IMPLEMENTATION.into(),
            model_hash: self.hash.clone(),
            descriptor: self.model.descriptor.clone(),
            input_hash,
            target: query.target,
            fallback: self.model.domain.high_level.clone(),
            verdict,
            exchangeability,
        })
    }

    /// The exchangeability tests at a descriptor, without a verdict.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a descriptor of the wrong length or with
    /// a non-finite entry.
    pub fn exchangeability(&self, features: &[f64]) -> Result<Exchangeability> {
        exchange::assess(
            &self.model.fit,
            &self.model.calibration,
            self.prepared.as_ref(),
            features,
        )
    }

    /// The nuclear gradient of the correction at a configuration, under the
    /// same rules as the correction itself: when [`Decision::ruling`] uses the
    /// rung, its gradient through the caller's descriptor Jacobian (rows per
    /// Cartesian coordinate, [`super::descriptor::Descriptor::jacobian`]'s
    /// layout) and the force interval measured on held-out gradients, or the
    /// reason there is none; otherwise neither ([`super::forces`]).
    ///
    /// # Errors
    /// As [`LearnedRung::decide`], and [`QError::InvalidInput`] or
    /// [`QError::Unsupported`] for a Jacobian of the wrong shape, with a
    /// non-finite entry, or past [`forces::MAX_COORDINATES`].
    pub fn force(&self, query: &Query<'_>, jacobian: &[f64]) -> Result<ForceAnswer> {
        // A malformed Jacobian is an error whatever the ruling, as a
        // malformed descriptor is.
        forces::check_jacobian(jacobian, self.model.fit.feature_count)?;
        let decision = self.decide(query)?;
        let ruling = decision.ruling();
        let (gradient, interval) = if ruling.correction().is_some() {
            let gradient = forces::gradient(
                &self.model.fit,
                &self.model.calibration,
                query.features,
                jacobian,
            )?;
            let interval = self.model.forces.as_ref().map_or_else(
                || ForceInterval::Uncalibrated {
                    reason: "not every held-out record carried gradients, so no force error \
                             was measured; the energy interval bounds values, not slopes, and \
                             is not transferred"
                        .into(),
                },
                ForceCalibration::interval,
            );
            (Some(gradient), Some(interval))
        } else {
            (None, None)
        };
        Ok(ForceAnswer {
            decision,
            ruling,
            gradient,
            interval,
        })
    }

    fn verdict(&self, query: &Query<'_>) -> Result<Verdict> {
        Ok(self.evaluate(query)?.0)
    }

    fn evaluate(&self, query: &Query<'_>) -> Result<(Verdict, Exchangeability)> {
        if let Some(target) = query.target
            && !(target.is_finite() && target > 0.0)
        {
            return Err(invalid(
                "target",
                format!("a target of {target} Hartree; it must be positive and finite"),
            ));
        }
        // The model is consulted first so that a malformed descriptor is an
        // error whatever the elements are.
        let prediction = self.model.fit.predict(query.features)?;
        let exchangeability = exchange::report(
            &self.model.calibration,
            self.prepared.as_ref(),
            query.features,
            prediction.variance_fraction,
        )?;
        if let Some(elements) = query.elements {
            let mut unseen: Vec<u8> = elements
                .iter()
                .copied()
                .filter(|z| !self.model.training.elements.contains(z))
                .collect();
            unseen.sort_unstable();
            if let Some(&atomic_number) = unseen.first() {
                return Ok((
                    Verdict::Dropped(DropReason::UnseenElement { atomic_number }),
                    exchangeability,
                ));
            }
        }
        let calibration = &self.model.calibration;
        if !calibration.in_distribution(prediction.variance_fraction) {
            return Ok((
                Verdict::Dropped(DropReason::OutOfDistribution {
                    statistic: prediction.variance_fraction,
                    threshold: calibration.threshold,
                }),
                exchangeability,
            ));
        }
        let half_width = calibration.half_width(prediction.deviation);
        let correction = calibration.centre(prediction.mean, prediction.deviation);
        let (lower, upper) = (correction - half_width, correction + half_width);
        if !(half_width.is_finite() && lower.is_finite() && upper.is_finite()) {
            return Err(invalid("features", "the interval is not finite"));
        }
        if let Some(target) = query.target
            && half_width > target
        {
            return Ok((
                Verdict::Dropped(DropReason::IntervalExceedsTarget { half_width, target }),
                exchangeability,
            ));
        }
        let verdict = Verdict::Eligible(Correction {
            correction,
            half_width,
            lower,
            upper,
            coverage: calibration.coverage,
            basis: ConfidenceBasis::Calibrated,
            statistic: prediction.variance_fraction,
            model_mean: prediction.mean,
            model_deviation: prediction.deviation,
            exchangeability,
        });
        Ok((verdict, exchangeability))
    }

    /// The error term an eligible correction contributes to a budget: the
    /// rung's error against its high level, symmetric about the corrected
    /// energy.
    ///
    /// The status is [`CalibrationStatus::Unverified`]: the configuration
    /// passed the envelope, and whether it is exchangeable with the held-out
    /// records is the caller's premise and is not established here. The
    /// high level's own error against the truth is a separate term the
    /// contract must add; a learned rung is never better than the level it
    /// was fitted to.
    #[must_use]
    pub fn error_term(&self, correction: &Correction) -> ErrorTerm {
        let model = &self.model;
        let mut term = ErrorTerm::symmetric(
            TermKind::Method,
            correction.half_width,
            ConfidenceBasis::Calibrated,
        );
        term.coverage = Some(correction.coverage);
        term.source = Some(format!(
            "learned rung {IMPLEMENTATION} {}: split-conformal interval on {} held-out records \
             of {}, {} against {}",
            &self.hash[..8],
            model.calibration.held_out.len(),
            model.domain.dataset,
            model.domain.low_level,
            model.domain.high_level,
        ));
        term.calibration = Some(CalibrationInfo {
            split_artifact: None,
            estimator: Some(model.calibration.interval_record.clone()),
            dataset: Some(model.domain.dataset.clone()),
            model: crate::Calibration::key(METHOD, &model.domain.levels()),
            reference: model.domain.high_level.clone(),
            quantity: QUANTITY.into(),
            sample_count: model.calibration.held_out.len(),
            nominal_coverage: correction.coverage,
            status: CalibrationStatus::Unverified,
            reasons: vec![
                format!(
                    "inside the envelope: unexplained-variance fraction {:e} at most the \
                     held-out threshold {:e}",
                    correction.statistic, model.calibration.threshold
                ),
                "marginal coverage assumes the job is exchangeable with the held-out records; \
                 not established"
                    .into(),
                exchange_reason(&correction.exchangeability),
            ],
        });
        term
    }
}

/// The content hash of a model, with the hasher's transient copy of its
/// numbers admitted against the memory budget.
fn identity(ctx: &Ctx, model: &Model) -> Result<String> {
    let fit = &model.fit;
    let numbers = fit.factor.len()
        + fit.weights.len()
        + fit.features.len()
        + fit.directions.len()
        + 8 * (model.calibration.training.len() + model.calibration.held_out.len());
    // The hasher walks a JSON value of the model: 32 bytes a number, and
    // slack for the tree around them.
    let _memory = Reservation::new(ctx, 40 * numbers as u64 + (1 << 20))?;
    Ok(content_hash(model, SCHEMA)?.to_hex())
}

/// The exchangeability tests as an error term's reason: what was tested and
/// not rejected, which is not what was established.
fn exchange_reason(report: &Exchangeability) -> String {
    let descriptor = match (report.descriptor_p_value, report.descriptor_level) {
        (Some(p), Some(level)) => {
            format!("; held-out nearest-neighbour p-value {p:.3}, rejecting at or below {level:.3}")
        }
        _ => "; the rung stores no held-out descriptors, so the nearest-neighbour test was not \
              run"
        .into(),
    };
    format!(
        "exchangeability tested, not rejected: envelope p-value {:.3}, rejecting at or below \
         {:.3}{descriptor}",
        report.envelope_p_value, report.envelope_level
    )
}

/// Everything [`LearnedRung::new`] requires of a model; the prepared
/// exchangeability reference when it stores one.
fn validate(ctx: &Ctx, model: &Model) -> Result<Option<Prepared>> {
    if model.implementation != IMPLEMENTATION {
        return Err(invalid(
            "rung.implementation",
            format!(
                "implementation {:?}; this build evaluates {IMPLEMENTATION:?}",
                model.implementation
            ),
        ));
    }
    model.domain.validate()?;
    model.descriptor.validate()?;
    model.fit.validate()?;
    let (fit, training, calibration) = (&model.fit, &model.training, &model.calibration);
    if fit.feature_count != model.descriptor.length {
        return Err(invalid(
            "rung.descriptor",
            format!(
                "the fit has {} features and the descriptor {}",
                fit.feature_count, model.descriptor.length
            ),
        ));
    }
    let hex = |hash: &str| hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit());
    let summary_holds = training.count == fit.points()
        && training.derivative_observations == fit.direction_points.len()
        && training.feature_min.len() == fit.feature_count
        && training.feature_max.len() == fit.feature_count
        && training
            .feature_min
            .iter()
            .zip(&training.feature_max)
            .all(|(low, high)| low.is_finite() && high.is_finite() && low <= high)
        && training.target.0.is_finite()
        && training.target.1.is_finite()
        && training.target.0 <= training.target.1
        && !training.elements.is_empty()
        && training.elements.windows(2).all(|pair| pair[0] < pair[1])
        && training.atoms.0 >= 1
        && training.atoms.0 <= training.atoms.1
        && hex(&training.records_hash)
        && hex(&training.held_out_hash);
    if !summary_holds {
        return Err(invalid(
            "rung.training",
            "the training summary does not describe the fit",
        ));
    }
    let samples_hold = calibration.training.len() == fit.points()
        && !calibration.held_out.is_empty()
        && calibration.held_out.len() <= MAX_RECORDS
        && calibration
            .training
            .iter()
            .zip(fit.loo_residuals.iter().zip(&fit.loo_deviations))
            .all(|(sample, (residual, deviation))| {
                sample.residual.to_bits() == residual.to_bits()
                    && sample.deviation.to_bits() == deviation.to_bits()
            })
        && calibration.bias.is_finite()
        && calibration.quantile.is_finite()
        && calibration.quantile >= 0.0
        && (0.0..=1.0).contains(&calibration.threshold);
    if !samples_hold {
        return Err(invalid(
            "rung.calibration",
            "the calibration samples do not belong to the fit",
        ));
    }
    if !(model.split.held_out_fraction > 0.0 && model.split.held_out_fraction < 1.0) {
        return Err(invalid(
            "rung.split",
            "the held-out fraction is not between zero and one",
        ));
    }
    calibration.replay(ctx, &model.domain)?;
    if let Some(forces) = &model.forces {
        let matches = forces.samples.len() == calibration.held_out.len()
            && forces
                .samples
                .iter()
                .zip(&calibration.held_out)
                .all(|(force, energy)| force.id == energy.id);
        if !matches {
            return Err(invalid(
                "rung.forces",
                "the force samples are not the held-out records of the energy calibration",
            ));
        }
        forces.replay(ctx, &model.domain)?;
    }
    model
        .exchange
        .as_ref()
        .map(|reference| {
            exchange::bind(fit, calibration, reference)?;
            exchange::prepare(ctx, reference.clone())
        })
        .transpose()
}
