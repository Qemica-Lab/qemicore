//! What every provider here is built from: a Gaussian-process regressor on
//! standardised features, a split-conformal interval and an
//! out-of-distribution envelope measured on held-out groups, a sealed weights
//! file, and the model card.
//!
//! # The regressor
//!
//! [`train`] takes [`Example`]s — a feature vector, a target, and the *group*
//! the example belongs to — and returns a [`Regressor`]:
//!
//! * the **split** is by group, never by example: every example of a group is
//!   on one side. A group is what makes two examples related (the atoms of
//!   one molecule, the orbitals of one reference), and an example held out
//!   beside its own group's training examples measures nothing. Groups are
//!   ordered by the content hash of `(seed, group name)`. When groups come
//!   in *families* — `H2O@0.9` and `H2O@1.1` are the family `H2O`, the text
//!   before the `@` — the first `round(fraction·n)` groups of each family
//!   are held out, never all of them, so every family trains; when every
//!   family is one group, whole groups are held out in key order until
//!   [`Settings::held_out_fraction`] of the examples are. Either way the
//!   split is a pure function of the names and the seed, fixed before any
//!   target is looked at;
//! * features are **standardised** by the training examples' mean and
//!   standard deviation, because the kernel of
//!   [`qemicore_uq::learned::gp`] has one length scale and features of
//!   different units would otherwise not be commensurate;
//! * training examples whose standardised features coincide bit for bit
//!   (two symmetry-equivalent atoms, two degenerate orbitals) are **merged**,
//!   their targets averaged: the process refuses two observations at one
//!   point, and the merge is recorded in the example's id;
//! * the fit is [`qemicore_uq::learned::gp::run`], called and not
//!   reimplemented, with the maximum-likelihood search;
//! * the **interval** is split-conformal: the training leave-one-out errors
//!   set a bias, the held-out errors set the half-width, through the uq
//!   crate's [`SplitEstimator`]. The process's own variance is not the
//!   reported uncertainty;
//! * the **envelope** is the share of prior variance the training set leaves
//!   unexplained at a query, with its threshold at the
//!   [`Settings::keep`]-quantile of the held-out values, the same estimator
//!   with its bias pinned at zero. Outside it a provider refuses and the
//!   deterministic default runs.
//!
//! This is the learned rung's discipline ([`qemicore_uq::learned::calibrate`])
//! generalised from one quantity to any: the calibration there names its
//! quantity as an energy correction, so it is not reused for an occupation,
//! a selection score or an overlap; the estimator under it is.
//!
//! # The weights file
//!
//! [`seal`] writes `{schema, hash, model}` with `hash` the blake3 content hash
//! of `model` under `schema`; [`open`] refuses a file whose schema or hash is
//! not what it says. JSON with exact float round-tripping, as the learned
//! rung writes; no safetensors (decided 2026-10-18: native kernel
//! models only).
//!
//! # What is not here
//!
//! - **Validity of the exchangeability premise.** A held-out group is
//!   exchangeable with a future query only if the query is drawn as the
//!   groups were; nothing here can check that, and every card says so.
//! - **Class-conditional coverage.** The interval is marginal over the
//!   held-out examples, which mix whatever the training data mixed.

use std::collections::{BTreeMap, BTreeSet};

use qemicore_common::ctx::Ctx;
use qemicore_common::hash::content_hash;
use qemicore_common::provenance::model_card::{MODEL_CARD_SCHEMA, ModelCard};
use qemicore_common::schema::error_term::EstimatorRecord;
use qemicore_common::{QError, Result};
use qemicore_uq::estimator::split::{Observation, Source};
use qemicore_uq::estimator::{self, ResidualUnits, SplitEstimator};
use qemicore_uq::learned::gp;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

/// Name of the splitting rule.
pub const SPLIT_RULE: &str = "group-hash-order/1";
/// Default fraction of the examples held out.
pub const HELD_OUT_FRACTION: f64 = 0.3;
/// Default nominal coverage of an interval.
pub const COVERAGE: f64 = 0.9;
/// Default probability with which an exchangeable query is kept.
pub const KEEP: f64 = 0.9;
/// Identity of the zero observation that pins the envelope's bias.
pub const ORIGIN: &str = "ai:envelope-origin";
/// What the envelope statistic is.
pub const STATISTIC: &str = "unexplained prior-variance fraction";
/// Runtime every model here declares.
pub const RUNTIME: &str = "native Gaussian-process regression (qemicore_uq::learned::gp, a \
     Cholesky factorisation over plain arrays) with a split-conformal interval and envelope \
     (qemicore_uq::estimator::split); weights as JSON under a blake3 content hash; no candle, \
     burn or safetensors";

/// One training or held-out example.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Example {
    /// Unique name.
    pub id: String,
    /// The group it belongs to: examples of a group are split together.
    pub group: String,
    /// Raw features.
    pub features: Vec<f64>,
    /// The value regressed.
    pub target: f64,
}

/// What a model was retrained on beyond the engine's own examples, by the
/// local-first flywheel ([`crate::flywheel`]); absent from committed weights,
/// key and all, so their files and hashes are what they were.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Retrained {
    /// The version, as the provider's identity carries it and a job names it
    /// (`learned:<version>`).
    pub version: String,
    /// Content hash of the store's finished runs ([`crate::flywheel::store_hash`]).
    pub store_hash: String,
    /// Finished runs and documents in the store, after deduplication.
    pub runs: usize,
    /// Of those, the ones that gave examples.
    pub used: usize,
    /// Examples added to the engine's own.
    pub examples: usize,
}

impl Retrained {
    /// The card's sentence for the data: the committed set plus the store's.
    #[must_use]
    pub fn statement(&self, committed: &str) -> String {
        format!(
            "{committed}, plus {} examples from {} of the {} finished runs of the store with              content hash {} (local-first flywheel; nothing left the machine)",
            self.examples, self.used, self.runs, self.store_hash
        )
    }
}

/// `base` in its order, then the examples of `added` whose ids are new, in
/// theirs: a store example never replaces a committed one.
///
/// # Errors
/// [`QError::InvalidInput`] when no example of `added` is new.
pub fn merged_examples(base: &[Example], added: &[Example]) -> Result<Vec<Example>> {
    let mut ids: BTreeSet<&str> = base.iter().map(|e| e.id.as_str()).collect();
    let mut out = base.to_vec();
    for example in added {
        if ids.insert(example.id.as_str()) {
            out.push(example.clone());
        }
    }
    if out.len() == base.len() {
        return Err(invalid(
            "flywheel.examples",
            "every example the store gave is already in the committed set; nothing to retrain on",
        ));
    }
    Ok(out)
}

/// The model identifier of a retrained version of `provider_id`.
#[must_use]
pub fn retrained_id(provider_id: &str, version: &str) -> String {
    format!("{provider_id}/{version}")
}

/// What the interval and the envelope are statements about: the metadata of
/// the conformal estimator. Assertions of the trainer, not checked.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Domain {
    /// Name of the example set.
    pub dataset: String,
    /// Engine version that produced the targets.
    pub engine: String,
    /// The model's identifier, the estimator's method slot.
    pub method: String,
    /// The level the targets were computed at, the estimator's basis slot.
    pub level: String,
    /// What the targets are measured against.
    pub reference: String,
    /// The quantity regressed.
    pub quantity: String,
    /// The population the examples were drawn from.
    pub system_class: String,
    /// Whether the target is an energy in Hartree.
    pub hartree: bool,
}

impl Domain {
    fn units(&self) -> ResidualUnits {
        if self.hartree {
            ResidualUnits::Hartree
        } else {
            ResidualUnits::Dimensionless
        }
    }
}

/// How to train.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    /// Fraction of examples held out, in `(0, 1)`.
    pub held_out_fraction: f64,
    /// Seed of the split.
    pub seed: u64,
    /// Nominal coverage of the interval.
    pub coverage: f64,
    /// Probability with which an exchangeable query is kept.
    pub keep: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            held_out_fraction: HELD_OUT_FRACTION,
            seed: 0,
            coverage: COVERAGE,
            keep: KEEP,
        }
    }
}

/// Per-feature centring and scaling, from the training examples.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Standardiser {
    /// Mean of each feature.
    pub mean: Vec<f64>,
    /// Standard deviation of each feature; one where it is zero.
    pub scale: Vec<f64>,
}

impl Standardiser {
    fn fit(rows: &[&[f64]]) -> Self {
        let d = rows[0].len();
        let n = rows.len() as f64;
        let mut mean = vec![0.0; d];
        for row in rows {
            for (m, x) in mean.iter_mut().zip(*row) {
                *m += x;
            }
        }
        for m in &mut mean {
            *m /= n;
        }
        let mut scale = vec![0.0; d];
        for row in rows {
            for ((s, x), m) in scale.iter_mut().zip(*row).zip(&mean) {
                *s += (x - m) * (x - m);
            }
        }
        for s in &mut scale {
            *s = (*s / n).sqrt();
            if !(s.is_finite() && *s > 0.0) {
                *s = 1.0;
            }
        }
        Self { mean, scale }
    }

    /// The standardised features.
    #[must_use]
    pub fn apply(&self, features: &[f64]) -> Vec<f64> {
        features
            .iter()
            .zip(&self.mean)
            .zip(&self.scale)
            .map(|((x, m), s)| (x - m) / s)
            .collect()
    }
}

/// What was measured at one example.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sample {
    /// The example's id (merged ids joined by `+`).
    pub id: String,
    /// Predicted minus observed; leave-one-out for a training example.
    pub residual: f64,
    /// The envelope statistic; zero for a training example.
    pub statistic: f64,
}

/// The measured interval and envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Calibration {
    /// Nominal coverage.
    pub coverage: f64,
    /// Keep probability.
    pub keep: f64,
    /// Median leave-one-out residual of the training examples.
    pub bias: f64,
    /// Held-out absolute-score quantile: the half-width.
    pub quantile: f64,
    /// Envelope threshold on the unexplained-variance fraction.
    pub threshold: f64,
    /// Leave-one-out samples of the training examples.
    pub training: Vec<Sample>,
    /// Held-out samples.
    pub held_out: Vec<Sample>,
    /// The estimator call behind the interval.
    pub interval_record: EstimatorRecord,
    /// The estimator call behind the threshold.
    pub threshold_record: EstimatorRecord,
}

/// A fitted, calibrated regressor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Regressor {
    /// What it is a model of.
    pub domain: Domain,
    /// The split rule, settings and the groups on each side.
    pub split: Split,
    /// Feature standardisation.
    pub standardiser: Standardiser,
    /// The fitted process, on standardised features.
    pub fit: gp::Fit,
    /// Interval and envelope.
    pub calibration: Calibration,
    /// Smallest and largest raw value of each training feature.
    pub feature_range: Vec<(f64, f64)>,
}

/// Which groups trained and which were held out.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Split {
    /// [`SPLIT_RULE`].
    pub rule: String,
    /// The settings trained with.
    pub settings: Settings,
    /// Training groups, in split-key order.
    pub training: Vec<String>,
    /// Held-out groups, in split-key order.
    pub held_out: Vec<String>,
}

/// A prediction with its interval, or the statement that the query is
/// outside the envelope.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Answer {
    /// The bias-corrected centre.
    pub centre: f64,
    /// The conformal half-width.
    pub half_width: f64,
    /// The envelope statistic at the query.
    pub statistic: f64,
    /// The threshold it is compared with.
    pub threshold: f64,
}

impl Answer {
    /// Whether the query lies inside the envelope.
    #[must_use]
    pub fn in_distribution(&self) -> bool {
        self.statistic <= self.threshold
    }
}

/// A refusal under `ai.<field>`.
pub(crate) fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: format!("ai.{field}"),
        message: message.into(),
    }
}

/// The refusal of a query outside a model's training distribution.
pub(crate) fn out_of_distribution(what: impl Into<String>) -> QError {
    QError::Unsupported {
        what: what.into(),
        hint: Some(
            "the learned provider refuses queries outside its training envelope; the \
             deterministic default runs instead"
                .into(),
        ),
    }
}

/// The family of a group: the text before its first `@`, or the group.
#[must_use]
pub fn family(group: &str) -> &str {
    group.split('@').next().unwrap_or(group)
}

/// Order the groups by `hash(seed, group)` and hold out from the front,
/// family by family when families have several groups.
fn split_groups(
    examples: &[Example],
    settings: &Settings,
) -> Result<(BTreeSet<String>, Vec<String>, Vec<String>)> {
    if !(settings.held_out_fraction > 0.0 && settings.held_out_fraction < 1.0) {
        return Err(invalid(
            "settings",
            "the held-out fraction must lie in (0, 1)",
        ));
    }
    let mut sizes: BTreeMap<&str, usize> = BTreeMap::new();
    for example in examples {
        *sizes.entry(example.group.as_str()).or_insert(0) += 1;
    }
    let mut keyed = Vec::with_capacity(sizes.len());
    for (&group, &size) in &sizes {
        let key = content_hash(&(settings.seed, group), "ai-split/1")?.to_hex();
        keyed.push((key, group.to_owned(), size));
    }
    keyed.sort();
    let mut families: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (_, group, _) in &keyed {
        families.entry(family(group)).or_default().push(group);
    }
    let mut held = BTreeSet::new();
    for groups in families.values() {
        let wanted = share(settings.held_out_fraction, groups.len());
        held.extend(
            groups
                .iter()
                .take(wanted.min(groups.len() - 1))
                .map(|g| (*g).to_owned()),
        );
    }
    if held.is_empty() {
        // Families of one group: hold out whole groups until the fraction of
        // examples is reached.
        let wanted = share(settings.held_out_fraction, examples.len());
        let mut count = 0;
        for (_, group, size) in &keyed {
            if count >= wanted {
                break;
            }
            count += size;
            held.insert(group.clone());
        }
    }
    let (held_order, trained): (Vec<String>, Vec<String>) = keyed
        .into_iter()
        .map(|(_, group, _)| group)
        .partition(|group| held.contains(group));
    if held_order.is_empty() || trained.is_empty() {
        return Err(invalid(
            "examples",
            "the split leaves one side empty; supply more groups",
        ));
    }
    Ok((held, trained, held_order))
}

/// Train a regressor; see the module documentation.
///
/// # Errors
/// [`QError::InvalidInput`] for no examples, ragged or non-finite features,
/// repeated ids, a split with an empty side, and whatever the fit or the
/// estimator refuses (notably a held-out set too small for the coverage or
/// the keep probability); memory and cancellation from the context.
pub fn train(
    ctx: &Ctx,
    examples: &[Example],
    domain: &Domain,
    settings: &Settings,
) -> Result<Regressor> {
    ctx.check_cancelled()?;
    let Some(first) = examples.first() else {
        return Err(invalid("examples", "no examples"));
    };
    let d = first.features.len();
    let mut ids = BTreeSet::new();
    for example in examples {
        if example.features.len() != d
            || d == 0
            || !example.features.iter().all(|x| x.is_finite())
            || !example.target.is_finite()
        {
            return Err(invalid(
                "examples",
                format!("example {:?} is ragged or not finite", example.id),
            ));
        }
        if !ids.insert(example.id.as_str()) {
            return Err(invalid(
                "examples",
                format!("the id {:?} is used twice", example.id),
            ));
        }
    }
    let (held_set, training_groups, held_groups) = split_groups(examples, settings)?;
    // Training examples in split-key order of their group, then by id.
    let rank: BTreeMap<&str, usize> = training_groups
        .iter()
        .enumerate()
        .map(|(i, g)| (g.as_str(), i))
        .collect();
    let mut training: Vec<&Example> = examples
        .iter()
        .filter(|e| !held_set.contains(&e.group))
        .collect();
    training.sort_by(|a, b| {
        rank[a.group.as_str()]
            .cmp(&rank[b.group.as_str()])
            .then_with(|| a.id.cmp(&b.id))
    });
    let mut held: Vec<&Example> = examples
        .iter()
        .filter(|e| held_set.contains(&e.group))
        .collect();
    held.sort_by(|a, b| a.id.cmp(&b.id));

    let rows: Vec<&[f64]> = training.iter().map(|e| e.features.as_slice()).collect();
    let standardiser = Standardiser::fit(&rows);
    let mut feature_range = vec![(f64::INFINITY, f64::NEG_INFINITY); d];
    for row in &rows {
        for (range, &x) in feature_range.iter_mut().zip(*row) {
            range.0 = range.0.min(x);
            range.1 = range.1.max(x);
        }
    }

    let merged = merge(&standardiser, &training);
    let points: Vec<gp::Point<'_>> = merged
        .iter()
        .map(|point| gp::Point {
            features: &point.features,
            value: point.target,
            directions: &[],
            derivatives: &[],
        })
        .collect();
    let fit = gp::run(&ctx.child("ai/fit"), &points, &gp::Settings::default())?;

    let training_samples: Vec<Sample> = merged
        .iter()
        .enumerate()
        .map(|(i, point)| Sample {
            id: point.ids.join("+"),
            residual: fit.loo_residuals[i],
            statistic: 0.0,
        })
        .collect();
    let mut held_samples = Vec::with_capacity(held.len());
    for example in &held {
        ctx.check_cancelled()?;
        let prediction = fit.predict(&standardiser.apply(&example.features))?;
        held_samples.push(Sample {
            id: example.id.clone(),
            residual: prediction.mean - example.target,
            statistic: prediction.variance_fraction,
        });
    }
    let calibration = measure(ctx, domain, settings, training_samples, held_samples)?;
    Ok(Regressor {
        domain: domain.clone(),
        split: Split {
            rule: SPLIT_RULE.to_owned(),
            settings: *settings,
            training: training_groups,
            held_out: held_groups,
        },
        standardiser,
        fit,
        calibration,
        feature_range,
    })
}

/// A training point after coincident examples are merged.
struct Merged {
    features: Vec<f64>,
    ids: Vec<String>,
    target: f64,
}

/// Merge training examples whose standardised features coincide bit for
/// bit, averaging their targets, in first-seen order.
fn merge(standardiser: &Standardiser, training: &[&Example]) -> Vec<Merged> {
    let mut merged: Vec<(Vec<f64>, Vec<String>, Vec<f64>)> = Vec::new();
    let mut index: BTreeMap<Vec<u64>, usize> = BTreeMap::new();
    for example in training {
        let x = standardiser.apply(&example.features);
        let key: Vec<u64> = x.iter().map(|v| v.to_bits()).collect();
        if let Some(&at) = index.get(&key) {
            merged[at].1.push(example.id.clone());
            merged[at].2.push(example.target);
        } else {
            index.insert(key, merged.len());
            merged.push((x, vec![example.id.clone()], vec![example.target]));
        }
    }
    merged
        .into_iter()
        .map(|(features, ids, targets)| Merged {
            features,
            ids,
            target: targets.iter().sum::<f64>() / targets.len() as f64,
        })
        .collect()
}

/// `round(fraction · n)`, for a fraction in `(0, 1)`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a fraction in (0, 1) of a count, rounded: non-negative and at most the count"
)]
fn share(fraction: f64, n: usize) -> usize {
    ((fraction * n as f64).round() as usize).min(n)
}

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

/// The two estimator calls, shared by [`train`] and [`Regressor::replay`].
fn measure(
    ctx: &Ctx,
    domain: &Domain,
    settings: &Settings,
    training: Vec<Sample>,
    held_out: Vec<Sample>,
) -> Result<Calibration> {
    let residuals = |s: &[Sample]| s.iter().map(|x| x.residual).collect::<Vec<_>>();
    let (train_values, held_values) = (residuals(&training), residuals(&held_out));
    let interval_training = observations(&training, &train_values);
    let interval_held = observations(&held_out, &held_values);
    let source = |training, calibration, quantity, units| Source {
        training,
        calibration,
        dataset: &domain.dataset,
        engine: &domain.engine,
        method: &domain.method,
        basis: &domain.level,
        reference: &domain.reference,
        quantity,
        system_class: &domain.system_class,
        units,
    };
    let interval = SplitEstimator::new(
        ctx,
        source(
            &interval_training,
            &interval_held,
            &domain.quantity,
            domain.units(),
        ),
    )?;
    let interval = estimator::estimate(ctx, &interval, &interval.request(settings.coverage))
        .map_err(|e| level_refused(e, held_out.len(), "coverage", settings.coverage))?;
    let statistics: Vec<f64> = held_out.iter().map(|s| s.statistic).collect();
    let origin = [Observation {
        id: ORIGIN,
        residual: 0.0,
    }];
    let envelope_held = observations(&held_out, &statistics);
    let envelope = SplitEstimator::new(
        ctx,
        source(
            &origin,
            &envelope_held,
            STATISTIC,
            ResidualUnits::Dimensionless,
        ),
    )?;
    let envelope = estimator::estimate(ctx, &envelope, &envelope.request(settings.keep))
        .map_err(|e| level_refused(e, held_out.len(), "keep", settings.keep))?;
    Ok(Calibration {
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

fn level_refused(error: QError, n: usize, name: &str, level: f64) -> QError {
    match error {
        QError::InvalidInput { message, .. } => invalid(
            "calibration",
            format!(
                "{n} held-out examples at {name} = {level}: {message}; hold out more groups or \
                 ask for a lower level"
            ),
        ),
        other => other,
    }
}

impl Regressor {
    /// The prediction at raw features, with its interval and envelope verdict.
    ///
    /// # Errors
    /// As [`gp::Fit::predict`].
    pub fn answer(&self, features: &[f64]) -> Result<Answer> {
        let prediction = self.fit.predict(&self.standardiser.apply(features))?;
        Ok(Answer {
            centre: prediction.mean - self.calibration.bias,
            half_width: self.calibration.quantile,
            statistic: prediction.variance_fraction,
            threshold: self.calibration.threshold,
        })
    }

    /// Check a regressor that was read: the fit's shapes, and the bias,
    /// quantile, threshold and both estimator records recomputed from the
    /// stored samples bit for bit.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] naming the first disagreement.
    pub fn replay(&self, ctx: &Ctx) -> Result<()> {
        self.fit.validate()?;
        let c = &self.calibration;
        let replayed = measure(
            ctx,
            &self.domain,
            &Settings {
                coverage: c.coverage,
                keep: c.keep,
                ..self.split.settings
            },
            c.training.clone(),
            c.held_out.clone(),
        )?;
        let same = replayed.bias.to_bits() == c.bias.to_bits()
            && replayed.quantile.to_bits() == c.quantile.to_bits()
            && replayed.threshold.to_bits() == c.threshold.to_bits()
            && replayed.interval_record == c.interval_record
            && replayed.threshold_record == c.threshold_record;
        if !same
            || self.standardiser.mean.len() != self.fit.feature_count
            || self.standardiser.scale.len() != self.fit.feature_count
        {
            return Err(invalid(
                "regressor",
                "the stored calibration is not what its samples give, or the shapes disagree",
            ));
        }
        Ok(())
    }

    /// Mean and largest absolute held-out residual.
    #[must_use]
    pub fn held_out_errors(&self) -> (f64, f64) {
        let samples = &self.calibration.held_out;
        let (mut sum, mut largest) = (0.0, 0.0_f64);
        for s in samples {
            sum += s.residual.abs();
            largest = largest.max(s.residual.abs());
        }
        (sum / samples.len().max(1) as f64, largest)
    }

    /// Held-out examples the interval covers, and how many there are.
    #[must_use]
    pub fn held_out_coverage(&self) -> (usize, usize) {
        let c = &self.calibration;
        let covered = c
            .held_out
            .iter()
            .filter(|s| (s.residual - c.bias).abs() <= c.quantile)
            .count();
        (covered, c.held_out.len())
    }

    /// Held-out examples inside the envelope, and how many there are.
    #[must_use]
    pub fn held_out_kept(&self) -> (usize, usize) {
        let c = &self.calibration;
        let kept = c
            .held_out
            .iter()
            .filter(|s| s.statistic <= c.threshold)
            .count();
        (kept, c.held_out.len())
    }
}

/// A sealed weights file.
#[derive(Serialize)]
struct FileOut<'a, T> {
    schema: &'a str,
    hash: &'a str,
    model: &'a T,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FileIn<T> {
    schema: String,
    hash: String,
    model: T,
}

/// Largest weights file read back.
pub const MAX_FILE_BYTES: usize = 4 << 20;

/// The content hash of a model under its schema.
///
/// # Errors
/// As [`content_hash`].
pub fn weights_hash<T: Serialize>(model: &T, schema: &str) -> Result<String> {
    Ok(content_hash(model, schema)?.to_hex())
}

/// Write `{schema, hash, model}`, newline-terminated.
///
/// # Errors
/// [`QError::Internal`] if serialisation fails.
pub fn seal<T: Serialize>(model: &T, schema: &str) -> Result<String> {
    let hash = weights_hash(model, schema)?;
    let mut text = serde_json::to_string(&FileOut {
        schema,
        hash: &hash,
        model,
    })
    .map_err(|error| QError::Internal {
        location: "ai::model::seal".into(),
        message: error.to_string(),
    })?;
    text.push('\n');
    Ok(text)
}

/// The `schema` a sealed file names, without reading the model; `None`
/// for text that is not one.
#[must_use]
pub fn schema_of(text: &str) -> Option<String> {
    if text.len() > MAX_FILE_BYTES {
        return None;
    }
    let value: serde_json::Value = serde_json::from_str(text).ok()?;
    value.get("schema")?.as_str().map(str::to_owned)
}

/// Read a sealed file of `schema`, returning the model and its hash.
///
/// # Errors
/// [`QError::Unsupported`] past [`MAX_FILE_BYTES`]; [`QError::InvalidInput`]
/// for text that does not parse, another schema, or a hash that is not the
/// content's.
pub fn open<T: Serialize + DeserializeOwned>(text: &str, schema: &str) -> Result<(T, String)> {
    if text.len() > MAX_FILE_BYTES {
        return Err(QError::Unsupported {
            what: format!(
                "a weights file of {} bytes; the ceiling is {MAX_FILE_BYTES}",
                text.len()
            ),
            hint: None,
        });
    }
    let file: FileIn<T> = serde_json::from_str(text)
        .map_err(|error| invalid("weights", format!("not a weights file: {error}")))?;
    if file.schema != schema {
        return Err(invalid(
            "weights.schema",
            format!("schema {:?}; this build reads {schema:?}", file.schema),
        ));
    }
    let hash = weights_hash(&file.model, schema)?;
    if hash != file.hash {
        return Err(invalid(
            "weights.hash",
            format!(
                "the file records hash {} and its content hashes to {hash}: altered or damaged",
                file.hash
            ),
        ));
    }
    Ok((file.model, hash))
}

/// The six model-card statements, assembled.
#[derive(Debug, Clone)]
pub struct CardText {
    /// Versioned model identifier.
    pub model_id: String,
    /// Content hash of the weights.
    pub weights_hash: String,
    /// What the model was fitted to.
    pub training_data: String,
    /// Where it may be used.
    pub validity_domain: Vec<String>,
    /// What was measured outside the training distribution.
    pub out_of_distribution: String,
    /// When the default runs instead.
    pub fallback_conditions: Vec<String>,
    /// The deterministic default replaced.
    pub deterministic_default: String,
}

impl CardText {
    /// The general card.
    #[must_use]
    pub fn card(self) -> ModelCard {
        ModelCard {
            schema: MODEL_CARD_SCHEMA.to_owned(),
            model_id: self.model_id,
            weights_hash: self.weights_hash,
            runtime: RUNTIME.to_owned(),
            training_data: self.training_data,
            validity_domain: self.validity_domain,
            out_of_distribution: self.out_of_distribution,
            fallback_conditions: self.fallback_conditions,
            deterministic_default: self.deterministic_default,
            detail_schema: None,
        }
    }
}

/// The calibration sentence every card carries for one regressor.
#[must_use]
pub fn calibration_statement(name: &str, regressor: &Regressor) -> String {
    let (mean, largest) = regressor.held_out_errors();
    let (covered, n) = regressor.held_out_coverage();
    let (kept, _) = regressor.held_out_kept();
    let c = &regressor.calibration;
    format!(
        "{name}: {} training points, {n} held out in {} groups; held-out mean |error| {mean:.3e}, \
         largest {largest:.3e}; conformal half-width {:.3e} at nominal {} ({covered}/{n} \
         held out covered); envelope threshold {:.4} at keep {} ({kept}/{n} held out kept)",
        regressor.fit.points(),
        regressor.split.held_out.len(),
        c.quantile,
        c.coverage,
        c.threshold,
        c.keep,
    )
}
