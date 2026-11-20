//! A Gaussian-process Δ-correction of a physical model against experiment,
//! calibrated on held-out chemical groups, with per-prediction intervals and
//! a domain flag.
//!
//! # What it corrects
//!
//! A continuum solvation model, or any model whose output `y_model` is
//! compared with a measured `y_exp`, errs systematically and in a way that
//! depends on what the model itself computed: Alibakhshi and Hartke (ML-PCM,
//! 2021) learn `y_exp − y_model` from the model's own energy decomposition,
//! cavity size and dielectric constant and cut a C-PCM error by a factor of
//! about six. This module learns that residual with the crate's Gaussian
//! process ([`super::gp`]) on a caller-supplied feature vector and adds the
//! posterior mean back:
//!
//! ```text
//! t = y_exp − y_model,     ŷ = y_model + (μ_GP(z) − b),     z = (x − c) / s
//! ```
//!
//! `x` is the raw feature vector, standardised by the training records'
//! mean `c` and population standard deviation `s` (a feature constant over
//! the training set keeps `s = 1`, so it adds nothing to training distances
//! and moves any query that differs from it away from every training point).
//! The kernel has one length scale for all features ([`super::kernel`]);
//! standardising is what makes that one scale meaningful.
//!
//! # Hyperparameters and kernel
//!
//! The length scale and the nugget are chosen by the profiled marginal
//! likelihood ([`super::gp`]'s nested grid), for each candidate kernel, on
//! the training groups alone; the kernel with the larger maximised marginal
//! likelihood is kept. Both kernels are fitted to the same targets, so their
//! likelihoods are comparable. The nugget search is wider than the energy
//! rung's ([`NUGGET_BOUNDS`]): experimental references carry noise (0.2–0.6
//! kcal/mol in FreeSolv's own estimates), and the search must be free to
//! read part of the residual as noise. On the FreeSolv group folds the
//! maximum lay at noise-to-signal ratios of 1e-3 to 2e-2, inside the bounds.
//!
//! # Why held-out groups, not random records
//!
//! The interval is split-conformal ([`super::calibrate`], called, not
//! reimplemented): a training-only bias from leave-one-out errors and a
//! quantile of errors (absolute by default, or normalised by the GP's own
//! deviation) on **calibration** records. Its coverage is
//! marginal over records exchangeable with the calibration set. Random splits
//! put close analogues of every calibration molecule into training and give
//! intervals that are too narrow for new chemistry: Delfos's errors roughly
//! triple from random to cluster splits, and ML-PCM's error rises from 0.4 to
//! about 1.5 kcal/mol when bromine is held out. So records carry a **group**
//! label (a functional-group family, a scaffold, a cluster: the caller's
//! choice), and training, calibration and test sets are unions of whole
//! groups ([`folds`]). The quantile is taken over calibration *records*
//! from groups the fit never saw; a new molecule is then covered at the
//! nominal level if it is exchangeable with those records, which is a
//! claim about new groups drawn like the calibration groups, and nothing
//! more. The test groups, touched by neither fit nor calibration, measure
//! the coverage that resulted ([`Model::evaluate`]).
//!
//! # The domain flag
//!
//! Three checks, any of which marks a query out of domain:
//!
//! * an element absent from every training and calibration record;
//! * a raw feature outside the training and calibration range widened by
//!   [`RANGE_MARGIN`] of its span (exact equality for a constant feature);
//! * the GP's unexplained-variance fraction above the envelope threshold
//!   measured on the calibration records ([`super::calibrate`]).
//!
//! Out of domain, the correction is **withheld** (the never-worse rule of
//! [`super::rung`]): the value is the base model's, and the interval is the
//! base model's own split-conformal interval on the same calibration
//! records, which is wider than the corrected one wherever the correction
//! helps. Its status is out-of-domain, because the base interval was not
//! measured on such molecules either.
//!
//! # Validity is tied to the level
//!
//! A residual model is a property of the base model at one level of theory
//! and one set of settings. [`Stamp`] records them, and [`Model::apply`]
//! refuses a query whose stamp differs in any field: the trained numbers
//! are not used elsewhere, not even with a warning.

use std::collections::{BTreeMap, BTreeSet};

use qemicore_common::ctx::Ctx;
use qemicore_common::hash::content_hash;
use qemicore_common::schema::error_term::{
    CalibrationInfo, CalibrationStatus, ConfidenceBasis, ErrorTerm, EstimatorRecord, TermKind,
};
use qemicore_common::units::HARTREE_PER_KCAL_MOL;
use qemicore_common::{QError, Result};
use serde::{Deserialize, Serialize};

use super::calibrate::{self, Calibration, Domain, Held};
use super::gp::{self, Fit, Hyper, Point, Search};
use super::kernel::Kernel;
use super::{MAX_FEATURES, MAX_OBSERVATIONS, MAX_RECORDS, invalid, text, too_large};
use crate::estimator::split::{Observation, Source, SplitEstimator};
use crate::estimator::{self, ResidualUnits};

/// Version of the stored model.
pub const SCHEMA: &str = "qemicore.uq.residual-model/1";
/// Name and version of the method, written in error-term sources.
pub const IMPLEMENTATION: &str = "native-residual-gp/1";
/// Method name of the base model's own interval.
pub const BASE_METHOD: &str = "RESIDUAL-BASE";
/// Default widening of each feature's admitted range, as a fraction of its
/// span over the training and calibration records.
pub const RANGE_MARGIN: f64 = 0.1;
/// Default bounds of the nugget (noise-to-signal ratio) search.
pub const NUGGET_BOUNDS: (f64, f64) = (1e-4, 1e1);
/// Default number of group folds.
pub const FOLDS: usize = 5;
/// Name and version of the group-fold rule.
pub const FOLD_RULE: &str = "group-hash-balanced/1";

/// The base model and level a residual model belongs to. Every field must
/// match before a model is applied.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stamp {
    /// The quantity corrected, with its convention.
    pub quantity: String,
    /// The base model and its settings, canonically written.
    pub model: String,
    /// Method and basis of the electronic structure under the model.
    pub level: String,
    /// The engine that computed the features, by name and version.
    pub engine: String,
    /// Version of the feature list.
    pub feature_schema: String,
    /// Names of the features, in order.
    pub feature_names: Vec<String>,
}

impl Stamp {
    /// Refuse empty or oversized text and feature lists.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] naming the field.
    pub fn validate(&self) -> Result<()> {
        text("stamp.quantity", &self.quantity)?;
        text("stamp.model", &self.model)?;
        text("stamp.level", &self.level)?;
        text("stamp.engine", &self.engine)?;
        text("stamp.feature_schema", &self.feature_schema)?;
        if self.feature_names.is_empty() || self.feature_names.len() > MAX_FEATURES {
            return Err(invalid(
                "stamp.feature_names",
                format!("between 1 and {MAX_FEATURES} features are needed"),
            ));
        }
        for name in &self.feature_names {
            text("stamp.feature_names", name)?;
        }
        Ok(())
    }

    /// The fields in which `other` differs from this stamp.
    #[must_use]
    pub fn mismatches(&self, other: &Self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.quantity != other.quantity {
            out.push("quantity");
        }
        if self.model != other.model {
            out.push("model");
        }
        if self.level != other.level {
            out.push("level");
        }
        if self.engine != other.engine {
            out.push("engine");
        }
        if self.feature_schema != other.feature_schema {
            out.push("feature_schema");
        }
        if self.feature_names != other.feature_names {
            out.push("feature_names");
        }
        out
    }
}

/// Where the references came from and what population they declare.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Provenance {
    /// Name and version of the reference data set.
    pub dataset: String,
    /// What the references are, e.g. `experiment`.
    pub reference: String,
    /// The population the records were drawn from, as declared.
    pub system_class: String,
    /// When the training run was made.
    pub date: String,
}

impl Provenance {
    fn validate(&self) -> Result<()> {
        text("provenance.dataset", &self.dataset)?;
        text("provenance.reference", &self.reference)?;
        text("provenance.system_class", &self.system_class)?;
        text("provenance.date", &self.date)
    }
}

/// One molecule: features, the base model's value and the reference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Record {
    /// A name, unique in the set.
    pub id: String,
    /// Its chemical group; groups are never split across sets.
    pub group: String,
    /// Raw features, in the stamp's order.
    pub features: Vec<f64>,
    /// Distinct atomic numbers present.
    pub elements: Vec<u32>,
    /// The base model's value, Hartree.
    pub base: f64,
    /// The reference value, Hartree.
    pub reference: f64,
}

/// The records and what they are records of.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingSet {
    /// The base model and level.
    pub stamp: Stamp,
    /// The references.
    pub provenance: Provenance,
    /// The molecules.
    pub records: Vec<Record>,
}

/// Which groups train, calibrate and test.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Partition {
    /// Groups the process is fitted to.
    pub training: Vec<String>,
    /// Groups the interval and the envelope are measured on.
    pub calibration: Vec<String>,
    /// Groups touched by neither, for evaluation; may be empty.
    pub test: Vec<String>,
}

/// How to train.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    /// Candidate kernels; the one of largest maximised marginal likelihood
    /// is kept.
    pub kernels: Vec<Kernel>,
    /// The hyperparameter search for each kernel.
    pub search: Search,
    /// The interval and envelope levels and the conformity score.
    pub calibration: calibrate::Settings,
    /// Widening of each feature's admitted range, fraction of its span.
    pub range_margin: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            kernels: vec![Kernel::Matern52, Kernel::SquaredExponential],
            search: Search {
                nugget: NUGGET_BOUNDS,
                ..Search::default()
            },
            // The absolute score, learned::calibrate's own default: on the
            // FreeSolv group folds it covered 0.94 of held-out records at
            // nominal 0.90 against 0.885 for the normalised score, whose
            // per-fold coverage ranged from 0.67 to 0.98
            // (data/solvation/delta-gp/README.md).
            calibration: calibrate::Settings::default(),
            range_margin: RANGE_MARGIN,
        }
    }
}

/// One kernel tried, and its maximised log marginal likelihood.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KernelTrial {
    /// The kernel.
    pub kernel: Kernel,
    /// Its length scale at the maximum, standardised-feature units.
    pub length_scale: f64,
    /// Its nugget at the maximum.
    pub nugget: f64,
    /// The maximised profiled log marginal likelihood.
    pub log_marginal_likelihood: f64,
}

/// The base model's own interval on the calibration records.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BaseInterval {
    /// Median of base minus reference over the training records, Hartree.
    pub median: f64,
    /// Split-conformal half-width about it at the model's coverage, Hartree.
    pub half_width: f64,
    /// The estimator call.
    pub record: EstimatorRecord,
}

/// Errors and coverage on a set of records, in kcal/mol.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Metrics {
    /// Records.
    pub count: usize,
    /// Distinct groups.
    pub groups: usize,
    /// Mean signed error of the base model, base minus reference.
    pub base_mse: f64,
    /// Mean absolute error of the base model.
    pub base_mae: f64,
    /// Root-mean-square error of the base model.
    pub base_rmse: f64,
    /// Mean signed error of the reported value (corrected in domain, base
    /// outside).
    pub corrected_mse: f64,
    /// Mean absolute error of the reported value.
    pub corrected_mae: f64,
    /// Root-mean-square error of the reported value.
    pub corrected_rmse: f64,
    /// Records in domain, where the correction was applied.
    pub in_domain: usize,
    /// Fraction of all records whose reported interval contains the
    /// reference.
    pub coverage: f64,
    /// The same fraction among the records in domain.
    pub in_domain_coverage: f64,
    /// Fraction of groups all of whose records are covered.
    pub group_coverage: f64,
    /// Mean half-width of the reported intervals.
    pub mean_half_width: f64,
}

/// A training or calibration record as stored: everything the model is
/// rebuilt and replayed from.
type Kept = Record;

/// The stored form of a trained model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stored {
    /// [`SCHEMA`].
    pub schema: String,
    /// [`IMPLEMENTATION`].
    pub implementation: String,
    /// The base model and level; applying elsewhere is refused.
    pub stamp: Stamp,
    /// The references.
    pub provenance: Provenance,
    /// The partition the model was built on.
    pub partition: Partition,
    /// The settings it was trained with.
    pub settings: Settings,
    /// Every kernel tried.
    pub trials: Vec<KernelTrial>,
    /// The kernel kept.
    pub kernel: Kernel,
    /// Its length scale.
    pub length_scale: f64,
    /// Its nugget.
    pub nugget: f64,
    /// The fit's log marginal likelihood, replayed bit for bit on load.
    pub log_marginal_likelihood: f64,
    /// Feature means over the training records.
    pub centre: Vec<f64>,
    /// Feature standard deviations over the training records, one where a
    /// feature is constant.
    pub scale: Vec<f64>,
    /// Lowest raw value of each feature over training and calibration.
    pub minimum: Vec<f64>,
    /// Highest raw value of each feature over training and calibration.
    pub maximum: Vec<f64>,
    /// Elements present in training or calibration records.
    pub elements: Vec<u32>,
    /// The training records.
    pub training: Vec<Kept>,
    /// The calibration records.
    pub calibration: Vec<Kept>,
    /// The interval and envelope measured on them.
    pub interval: Calibration,
    /// The base model's own interval on the same records.
    pub base_interval: BaseInterval,
    /// Metrics on the test groups, when there were any.
    pub test_metrics: Option<Metrics>,
}

/// A trained model: the stored form and the process rebuilt from it.
#[derive(Debug, Clone)]
pub struct Model {
    stored: Stored,
    fit: Fit,
    hash: String,
}

/// What was found about a query's domain.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DomainCheck {
    /// Elements of the query absent from training and calibration.
    pub unseen_elements: Vec<u32>,
    /// Features outside their admitted range.
    pub out_of_range: Vec<String>,
    /// The GP's unexplained-variance fraction at the query.
    pub variance_fraction: f64,
    /// The envelope threshold on it.
    pub threshold: f64,
}

impl DomainCheck {
    /// Whether every check passed.
    #[must_use]
    pub fn in_domain(&self) -> bool {
        self.unseen_elements.is_empty()
            && self.out_of_range.is_empty()
            && self.variance_fraction <= self.threshold
    }

    /// One sentence per failed check.
    #[must_use]
    pub fn reasons(&self) -> Vec<String> {
        let mut out = Vec::new();
        if !self.unseen_elements.is_empty() {
            out.push(format!(
                "elements {:?} (Z) are absent from every training and calibration record",
                self.unseen_elements
            ));
        }
        if !self.out_of_range.is_empty() {
            out.push(format!(
                "features {:?} lie outside the training and calibration range",
                self.out_of_range
            ));
        }
        if self.variance_fraction > self.threshold {
            out.push(format!(
                "unexplained-variance fraction {:.4} exceeds the calibration envelope {:.4}",
                self.variance_fraction, self.threshold
            ));
        }
        out
    }
}

/// One query: the features of a new calculation at the model's stamp.
#[derive(Debug, Clone, Copy)]
pub struct Query<'a> {
    /// Raw features, in the stamp's order.
    pub features: &'a [f64],
    /// Distinct atomic numbers present.
    pub elements: &'a [u32],
    /// The base model's value, Hartree.
    pub base: f64,
}

/// The answer for one query, in Hartree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Correction {
    /// The base model's value.
    pub base: f64,
    /// The reported value: corrected in domain, the base outside.
    pub value: f64,
    /// Lower end of the interval for the reference.
    pub lower: f64,
    /// Upper end.
    pub upper: f64,
    /// The interval's nominal marginal coverage.
    pub coverage: f64,
    /// Whether the correction was applied.
    pub applied: bool,
    /// The GP's posterior mean of `reference − base`, less the training bias.
    pub correction: f64,
    /// The GP's own predictive standard deviation, noise included:
    /// model-conditional, reported, never used as the interval.
    pub gp_sigma: f64,
    /// The domain checks.
    pub domain: DomainCheck,
}

impl Correction {
    /// Whether the interval contains `reference`.
    #[must_use]
    pub fn covers(&self, reference: f64) -> bool {
        self.lower <= reference && reference <= self.upper
    }
}

fn kcal(hartree: f64) -> f64 {
    hartree / HARTREE_PER_KCAL_MOL
}

/// Group folds: groups ordered by the hash of `(seed, label)`, each placed
/// in the fold holding the fewest records so far, ties to the lowest index.
/// Partition `i` tests fold `i`, calibrates on fold `i + 1 (mod k)` and
/// trains on the rest. A pure function of the labels, the sizes and the
/// seed; no value is looked at.
///
/// # Errors
/// [`QError::InvalidInput`] for `k < 3`, fewer than `k` groups, or an
/// empty or whitespace-padded label.
pub fn folds(records: &[Record], k: usize, seed: u64) -> Result<Vec<Partition>> {
    if k < 3 {
        return Err(invalid(
            "folds",
            "at least three folds: one trains, one calibrates, one tests",
        ));
    }
    let mut sizes: BTreeMap<&str, usize> = BTreeMap::new();
    for record in records {
        if record.group.trim().is_empty() || record.group != record.group.trim() {
            return Err(invalid(
                "records.group",
                format!("record {:?} has an empty or padded group label", record.id),
            ));
        }
        *sizes.entry(record.group.as_str()).or_default() += 1;
    }
    if sizes.len() < k {
        return Err(invalid(
            "folds",
            format!("{} groups cannot fill {k} folds", sizes.len()),
        ));
    }
    let mut keyed = Vec::with_capacity(sizes.len());
    for (label, size) in &sizes {
        keyed.push((
            content_hash(&(seed, label), "residual-fold/1")?.to_hex(),
            *label,
            *size,
        ));
    }
    keyed.sort();
    let mut fold_groups: Vec<Vec<String>> = vec![Vec::new(); k];
    let mut fold_sizes = vec![0_usize; k];
    for (_, label, size) in keyed {
        let (target, _) = fold_sizes
            .iter()
            .enumerate()
            .min_by_key(|(index, held)| (**held, *index))
            .unwrap_or((0, &0));
        fold_groups[target].push(label.to_string());
        fold_sizes[target] += size;
    }
    for groups in &mut fold_groups {
        groups.sort();
    }
    Ok((0..k)
        .map(|i| {
            let calibration_fold = (i + 1) % k;
            let mut training: Vec<String> = (0..k)
                .filter(|j| *j != i && *j != calibration_fold)
                .flat_map(|j| fold_groups[j].iter().cloned())
                .collect();
            training.sort();
            Partition {
                training,
                calibration: fold_groups[calibration_fold].clone(),
                test: fold_groups[i].clone(),
            }
        })
        .collect())
}

/// Refuse malformed records against the stamp.
fn check_records(set: &TrainingSet) -> Result<()> {
    set.stamp.validate()?;
    set.provenance.validate()?;
    let d = set.stamp.feature_names.len();
    if set.records.len() > MAX_RECORDS {
        return Err(too_large(format!(
            "{} records; the ceiling is {MAX_RECORDS}",
            set.records.len()
        )));
    }
    let mut ids = BTreeSet::new();
    for record in &set.records {
        text("records.id", &record.id)?;
        text("records.group", &record.group)?;
        if !ids.insert(record.id.as_str()) {
            return Err(invalid(
                "records.id",
                format!("{:?} appears twice", record.id),
            ));
        }
        if record.features.len() != d {
            return Err(invalid(
                "records.features",
                format!(
                    "record {:?} has {} features; the stamp names {d}",
                    record.id,
                    record.features.len()
                ),
            ));
        }
        if !(record.base.is_finite()
            && record.reference.is_finite()
            && record.features.iter().all(|value| value.is_finite()))
        {
            return Err(invalid(
                "records",
                format!(
                    "record {:?} carries a non-finite number; a failed calculation cannot be \
                     a record",
                    record.id
                ),
            ));
        }
        if record.elements.is_empty() {
            return Err(invalid(
                "records.elements",
                format!("record {:?} lists no elements", record.id),
            ));
        }
    }
    Ok(())
}

/// The records of `groups`, in input order, refusing a group no record has.
fn select<'a>(records: &'a [Record], groups: &[String], role: &str) -> Result<Vec<&'a Record>> {
    let wanted: BTreeSet<&str> = groups.iter().map(String::as_str).collect();
    let chosen: Vec<&Record> = records
        .iter()
        .filter(|record| wanted.contains(record.group.as_str()))
        .collect();
    let present: BTreeSet<&str> = chosen.iter().map(|record| record.group.as_str()).collect();
    if let Some(missing) = wanted.difference(&present).next() {
        return Err(invalid(
            "partition",
            format!("{role} group {missing:?} has no records"),
        ));
    }
    Ok(chosen)
}

fn standardiser(training: &[&Record], d: usize) -> (Vec<f64>, Vec<f64>) {
    let n = training.len() as f64;
    let mut centre = vec![0.0; d];
    for record in training {
        for (c, x) in centre.iter_mut().zip(&record.features) {
            *c += x;
        }
    }
    for c in &mut centre {
        *c /= n;
    }
    let mut scale = vec![0.0; d];
    for record in training {
        for ((s, x), c) in scale.iter_mut().zip(&record.features).zip(&centre) {
            *s += (x - c) * (x - c);
        }
    }
    for (j, s) in scale.iter_mut().enumerate() {
        *s = (*s / n).sqrt();
        // Constancy is tested on the values, not on the rounded spread,
        // which is a few ulps rather than zero for a constant feature.
        let first = training[0].features[j];
        let constant = training
            .iter()
            .all(|record| record.features[j].to_bits() == first.to_bits());
        if constant || !(s.is_finite() && *s > 0.0) {
            *s = 1.0;
        }
    }
    (centre, scale)
}

fn standardise(features: &[f64], centre: &[f64], scale: &[f64]) -> Vec<f64> {
    features
        .iter()
        .zip(centre)
        .zip(scale)
        .map(|((x, c), s)| (x - c) / s)
        .collect()
}

fn calibration_domain(stamp: &Stamp, provenance: &Provenance) -> Domain {
    Domain {
        dataset: provenance.dataset.clone(),
        engine: stamp.engine.clone(),
        low_level: format!("{} at {}", stamp.model, stamp.level),
        high_level: provenance.reference.clone(),
        system_class: provenance.system_class.clone(),
    }
}

/// Fit the process with fixed hyperparameters on the stored training
/// records: the path both training and loading take, so a loaded model is
/// the trained one to the bit.
fn refit(
    ctx: &Ctx,
    training: &[Record],
    centre: &[f64],
    scale: &[f64],
    kernel: Kernel,
    length_scale: f64,
    nugget: f64,
) -> Result<Fit> {
    let z: Vec<Vec<f64>> = training
        .iter()
        .map(|record| standardise(&record.features, centre, scale))
        .collect();
    let points: Vec<Point<'_>> = training
        .iter()
        .zip(&z)
        .map(|(record, features)| Point {
            features,
            value: record.reference - record.base,
            directions: &[],
            derivatives: &[],
        })
        .collect();
    gp::run(
        ctx,
        &points,
        &gp::Settings {
            kernel,
            hyper: Hyper::Fixed {
                length_scale,
                nugget,
            },
        },
    )
}

/// What the interval and the base interval are measured from.
struct Parts<'a> {
    stamp: &'a Stamp,
    provenance: &'a Provenance,
    training: &'a [Record],
    calibration: &'a [Record],
    centre: &'a [f64],
    scale: &'a [f64],
}

fn measure_interval(
    ctx: &Ctx,
    fit: &Fit,
    parts: &Parts<'_>,
    settings: &calibrate::Settings,
) -> Result<Calibration> {
    let ids: Vec<&str> = parts
        .training
        .iter()
        .map(|record| record.id.as_str())
        .collect();
    let z: Vec<Vec<f64>> = parts
        .calibration
        .iter()
        .map(|record| standardise(&record.features, parts.centre, parts.scale))
        .collect();
    let held: Vec<Held<'_>> = parts
        .calibration
        .iter()
        .zip(&z)
        .map(|(record, features)| Held {
            id: &record.id,
            features,
            reference: record.reference - record.base,
        })
        .collect();
    calibrate::run(
        ctx,
        fit,
        &calibration_domain(parts.stamp, parts.provenance),
        &ids,
        &held,
        settings,
    )
}

fn measure_base(ctx: &Ctx, parts: &Parts<'_>, coverage: f64) -> Result<BaseInterval> {
    let (stamp, provenance) = (parts.stamp, parts.provenance);
    let observe = |records: &[Record]| -> Vec<(String, f64)> {
        records
            .iter()
            .map(|record| (record.id.clone(), record.base - record.reference))
            .collect()
    };
    let (train, cal) = (observe(parts.training), observe(parts.calibration));
    let train_obs: Vec<Observation<'_>> = train
        .iter()
        .map(|(id, residual)| Observation {
            id,
            residual: *residual,
        })
        .collect();
    let cal_obs: Vec<Observation<'_>> = cal
        .iter()
        .map(|(id, residual)| Observation {
            id,
            residual: *residual,
        })
        .collect();
    let levels = format!("{} at {}", stamp.model, stamp.level);
    let estimator = SplitEstimator::new(
        ctx,
        Source {
            training: &train_obs,
            calibration: &cal_obs,
            dataset: &provenance.dataset,
            engine: &stamp.engine,
            method: BASE_METHOD,
            basis: &levels,
            reference: &provenance.reference,
            quantity: &stamp.quantity,
            system_class: &provenance.system_class,
            units: ResidualUnits::Hartree,
        },
    )?;
    let estimate = estimator::estimate(ctx, &estimator, &estimator.request(coverage))?;
    Ok(BaseInterval {
        median: estimate.prediction().median,
        half_width: estimate.prediction().half_width,
        record: estimate.record().clone(),
    })
}

/// The training, calibration and test records of a partition, refusing a
/// group given two roles or a group with no records.
fn roles(
    set: &TrainingSet,
    partition: &Partition,
) -> Result<(Vec<Record>, Vec<Record>, Vec<Record>)> {
    let roles = [&partition.training, &partition.calibration, &partition.test];
    let mut seen = BTreeSet::new();
    for groups in roles {
        for group in groups {
            if !seen.insert(group.as_str()) {
                return Err(invalid(
                    "partition",
                    format!("group {group:?} is given more than one role"),
                ));
            }
        }
    }
    let training: Vec<Record> = select(&set.records, &partition.training, "training")?
        .into_iter()
        .cloned()
        .collect();
    let calibration: Vec<Record> = select(&set.records, &partition.calibration, "calibration")?
        .into_iter()
        .cloned()
        .collect();
    let test: Vec<Record> = select(&set.records, &partition.test, "test")?
        .into_iter()
        .cloned()
        .collect();
    Ok((training, calibration, test))
}

/// Every candidate kernel fitted by maximum likelihood on the training
/// records, and the trial with the larger maximised marginal likelihood.
fn choose_kernel(
    ctx: &Ctx,
    training: &[Record],
    centre: &[f64],
    scale: &[f64],
    settings: &Settings,
) -> Result<(Vec<KernelTrial>, KernelTrial)> {
    let z: Vec<Vec<f64>> = training
        .iter()
        .map(|record| standardise(&record.features, centre, scale))
        .collect();
    let points: Vec<Point<'_>> = training
        .iter()
        .zip(&z)
        .map(|(record, features)| Point {
            features,
            value: record.reference - record.base,
            directions: &[],
            derivatives: &[],
        })
        .collect();
    let mut trials = Vec::with_capacity(settings.kernels.len());
    for &kernel in &settings.kernels {
        let fit = gp::run(
            ctx,
            &points,
            &gp::Settings {
                kernel,
                hyper: Hyper::MaximumLikelihood(settings.search),
            },
        )?;
        trials.push(KernelTrial {
            kernel,
            length_scale: fit.length_scale,
            nugget: fit.nugget,
            log_marginal_likelihood: fit.log_marginal_likelihood,
        });
    }
    let best = trials
        .iter()
        .copied()
        .reduce(|held, next| {
            if next.log_marginal_likelihood > held.log_marginal_likelihood {
                next
            } else {
                held
            }
        })
        .ok_or_else(|| invalid("settings.kernels", "no candidate kernel"))?;
    Ok((trials, best))
}

/// Train, calibrate and (when the partition has test groups) evaluate a
/// residual model.
///
/// # Errors
/// [`QError::InvalidInput`] for a malformed stamp, provenance, record or
/// partition (a group in two roles, a group with no records), no candidate
/// kernel, a range margin that is negative or not finite, and everything
/// [`gp::run`] and [`calibrate::run`] refuse, **including a calibration set
/// too small for the coverage or the envelope level**;
/// [`QError::Unsupported`] past the record and observation ceilings; the
/// context's memory and cancellation refusals.
pub fn run(
    ctx: &Ctx,
    set: &TrainingSet,
    partition: &Partition,
    settings: &Settings,
) -> Result<Model> {
    let ctx = ctx.child("residual-gp");
    ctx.check_cancelled()?;
    check_records(set)?;
    if settings.kernels.is_empty() {
        return Err(invalid("settings.kernels", "no candidate kernel"));
    }
    if !(settings.range_margin.is_finite() && settings.range_margin >= 0.0) {
        return Err(invalid(
            "settings.range_margin",
            "must be finite and non-negative",
        ));
    }
    let (training, calibration, test) = roles(set, partition)?;
    if training.len() > MAX_OBSERVATIONS {
        return Err(too_large(format!(
            "{} training records; the ceiling is {MAX_OBSERVATIONS}",
            training.len()
        )));
    }
    if training.is_empty() || calibration.is_empty() {
        return Err(invalid(
            "partition",
            "training and calibration groups must both have records",
        ));
    }
    let d = set.stamp.feature_names.len();
    let refs: Vec<&Record> = training.iter().collect();
    let (centre, scale) = standardiser(&refs, d);

    let (trials, best) = choose_kernel(&ctx, &training, &centre, &scale, settings)?;
    let fit = refit(
        &ctx,
        &training,
        &centre,
        &scale,
        best.kernel,
        best.length_scale,
        best.nugget,
    )?;
    let parts = Parts {
        stamp: &set.stamp,
        provenance: &set.provenance,
        training: &training,
        calibration: &calibration,
        centre: &centre,
        scale: &scale,
    };
    let interval = measure_interval(&ctx, &fit, &parts, &settings.calibration)?;
    let base_interval = measure_base(&ctx, &parts, settings.calibration.coverage)?;
    let mut minimum = vec![f64::INFINITY; d];
    let mut maximum = vec![f64::NEG_INFINITY; d];
    let mut elements = BTreeSet::new();
    for record in training.iter().chain(&calibration) {
        for ((low, high), x) in minimum.iter_mut().zip(&mut maximum).zip(&record.features) {
            *low = low.min(*x);
            *high = high.max(*x);
        }
        elements.extend(record.elements.iter().copied());
    }
    let stored = Stored {
        schema: SCHEMA.into(),
        implementation: IMPLEMENTATION.into(),
        stamp: set.stamp.clone(),
        provenance: set.provenance.clone(),
        partition: partition.clone(),
        settings: settings.clone(),
        trials,
        kernel: best.kernel,
        length_scale: best.length_scale,
        nugget: best.nugget,
        log_marginal_likelihood: fit.log_marginal_likelihood,
        centre,
        scale,
        minimum,
        maximum,
        elements: elements.into_iter().collect(),
        training,
        calibration,
        interval,
        base_interval,
        test_metrics: None,
    };
    let mut model = Model {
        hash: String::new(),
        stored,
        fit,
    };
    if !test.is_empty() {
        model.stored.test_metrics = Some(model.evaluate(&test)?);
    }
    model.hash = content_hash(&model.stored, SCHEMA)?.to_hex();
    Ok(model)
}

impl Model {
    /// The stored form.
    #[must_use]
    pub fn stored(&self) -> &Stored {
        &self.stored
    }

    /// The content hash of the stored form.
    #[must_use]
    pub fn hash(&self) -> &str {
        &self.hash
    }

    /// The stamp the model may be applied at.
    #[must_use]
    pub fn stamp(&self) -> &Stamp {
        &self.stored.stamp
    }

    /// The stored form as compact JSON, every float round-tripping exactly.
    ///
    /// # Errors
    /// [`QError::Internal`] if serialisation fails.
    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string(&self.stored).map_err(|error| QError::Internal {
            location: "learned::residual::to_json".into(),
            message: error.to_string(),
        })
    }

    /// Read a stored model, refuse it unless its stamp is `expected` in
    /// every field, rebuild the process with the stored hyperparameters,
    /// and require the log marginal likelihood, the interval, the envelope
    /// and the base interval to come out bit for bit as stored.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for malformed JSON, another schema, or a
    /// stored figure the replay does not reproduce; [`QError::Unsupported`]
    /// when the stamp differs from `expected`; the refusals of the refit.
    pub fn from_json(ctx: &Ctx, text: &str, expected: &Stamp) -> Result<Self> {
        let stored: Stored = serde_json::from_str(text)
            .map_err(|error| invalid("model", format!("not a stored residual model: {error}")))?;
        if stored.schema != SCHEMA || stored.implementation != IMPLEMENTATION {
            return Err(invalid(
                "model.schema",
                format!(
                    "{} / {}; this build reads {SCHEMA} / {IMPLEMENTATION}",
                    stored.schema, stored.implementation
                ),
            ));
        }
        refuse_stamp(&stored.stamp, expected)?;
        let d = stored.stamp.feature_names.len();
        if [
            stored.centre.len(),
            stored.scale.len(),
            stored.minimum.len(),
            stored.maximum.len(),
        ]
        .iter()
        .any(|len| *len != d)
        {
            return Err(invalid("model", "feature arrays do not match the stamp"));
        }
        let set = TrainingSet {
            stamp: stored.stamp.clone(),
            provenance: stored.provenance.clone(),
            records: stored
                .training
                .iter()
                .chain(&stored.calibration)
                .cloned()
                .collect(),
        };
        check_records(&set)?;
        let fit = refit(
            ctx,
            &stored.training,
            &stored.centre,
            &stored.scale,
            stored.kernel,
            stored.length_scale,
            stored.nugget,
        )?;
        if fit.log_marginal_likelihood.to_bits() != stored.log_marginal_likelihood.to_bits() {
            return Err(invalid(
                "model",
                "the refitted process does not reproduce the stored marginal likelihood",
            ));
        }
        let parts = Parts {
            stamp: &stored.stamp,
            provenance: &stored.provenance,
            training: &stored.training,
            calibration: &stored.calibration,
            centre: &stored.centre,
            scale: &stored.scale,
        };
        let interval = measure_interval(ctx, &fit, &parts, &stored.settings.calibration)?;
        let base = measure_base(ctx, &parts, stored.settings.calibration.coverage)?;
        if interval != stored.interval || base != stored.base_interval {
            return Err(invalid(
                "model",
                "the stored interval, envelope or base interval is not what the stored records \
                 give",
            ));
        }
        let hash = content_hash(&stored, SCHEMA)?.to_hex();
        Ok(Self { stored, fit, hash })
    }

    /// The domain checks at a query, without a prediction's interval.
    fn domain(&self, query: &Query<'_>, variance_fraction: f64) -> DomainCheck {
        let stored = &self.stored;
        let unseen_elements: Vec<u32> = query
            .elements
            .iter()
            .copied()
            .filter(|z| !stored.elements.contains(z))
            .collect::<BTreeSet<u32>>()
            .into_iter()
            .collect();
        let margin = stored.settings.range_margin;
        let out_of_range = stored
            .stamp
            .feature_names
            .iter()
            .zip(query.features)
            .zip(stored.minimum.iter().zip(&stored.maximum))
            .filter(|((_, x), (low, high))| {
                let span = *high - *low;
                if span > 0.0 {
                    **x < *low - margin * span || **x > *high + margin * span
                } else {
                    (**x - *low).abs() > 1e-9 * low.abs().max(1.0)
                }
            })
            .map(|((name, _), _)| name.clone())
            .collect();
        DomainCheck {
            unseen_elements,
            out_of_range,
            variance_fraction,
            threshold: stored.interval.threshold,
        }
    }

    /// The corrected value, its interval and the domain flag at a query.
    ///
    /// # Errors
    /// [`QError::Unsupported`] when `stamp` differs from the model's in any
    /// field: the trained numbers are valid only at the stamp they were
    /// trained at. [`QError::InvalidInput`] for a feature vector of the
    /// wrong length, or a non-finite feature or base.
    pub fn apply(&self, stamp: &Stamp, query: &Query<'_>) -> Result<Correction> {
        refuse_stamp(&self.stored.stamp, stamp)?;
        if query.features.len() != self.stored.centre.len() {
            return Err(invalid(
                "query.features",
                format!(
                    "{} features for a model of {}",
                    query.features.len(),
                    self.stored.centre.len()
                ),
            ));
        }
        if !query.base.is_finite() {
            return Err(invalid("query.base", "not finite"));
        }
        let z = standardise(query.features, &self.stored.centre, &self.stored.scale);
        let prediction = self.fit.predict(&z)?;
        let interval = &self.stored.interval;
        let domain = self.domain(query, prediction.variance_fraction);
        let correction = interval.centre(prediction.mean, prediction.deviation);
        let coverage = interval.coverage;
        if domain.in_domain() {
            let half = interval.half_width(prediction.deviation);
            let value = query.base + correction;
            Ok(Correction {
                base: query.base,
                value,
                lower: value - half,
                upper: value + half,
                coverage,
                applied: true,
                correction,
                gp_sigma: prediction.deviation,
                domain,
            })
        } else {
            // Base minus reference has median `m`: the reference is centred
            // at `base − m`.
            let base = &self.stored.base_interval;
            let centre = query.base - base.median;
            Ok(Correction {
                base: query.base,
                value: query.base,
                lower: centre - base.half_width,
                upper: centre + base.half_width,
                coverage,
                applied: false,
                correction,
                gp_sigma: prediction.deviation,
                domain,
            })
        }
    }

    /// Errors and coverage on `records` (test groups the model never saw),
    /// in kcal/mol.
    ///
    /// # Errors
    /// As [`Model::apply`] for each record.
    pub fn evaluate(&self, records: &[Record]) -> Result<Metrics> {
        if records.is_empty() {
            return Err(invalid("records", "nothing to evaluate"));
        }
        let n = records.len() as f64;
        let (mut base_sum, mut base_abs, mut base_sq) = (0.0, 0.0, 0.0);
        let (mut sum, mut abs, mut sq, mut width) = (0.0, 0.0, 0.0, 0.0);
        let (mut in_domain, mut covered, mut covered_in) = (0_usize, 0_usize, 0_usize);
        let mut groups: BTreeMap<&str, bool> = BTreeMap::new();
        for record in records {
            let answer = self.apply(
                &self.stored.stamp,
                &Query {
                    features: &record.features,
                    elements: &record.elements,
                    base: record.base,
                },
            )?;
            let base_error = kcal(record.base - record.reference);
            let error = kcal(answer.value - record.reference);
            base_sum += base_error;
            base_abs += base_error.abs();
            base_sq += base_error * base_error;
            sum += error;
            abs += error.abs();
            sq += error * error;
            width += kcal(0.5 * (answer.upper - answer.lower));
            let hit = answer.covers(record.reference);
            covered += usize::from(hit);
            if answer.applied {
                in_domain += 1;
                covered_in += usize::from(hit);
            }
            let entry = groups.entry(record.group.as_str()).or_insert(true);
            *entry &= hit;
        }
        let group_count = groups.len();
        Ok(Metrics {
            count: records.len(),
            groups: group_count,
            base_mse: base_sum / n,
            base_mae: base_abs / n,
            base_rmse: (base_sq / n).sqrt(),
            corrected_mse: sum / n,
            corrected_mae: abs / n,
            corrected_rmse: (sq / n).sqrt(),
            in_domain,
            coverage: covered as f64 / n,
            in_domain_coverage: if in_domain == 0 {
                f64::NAN
            } else {
                covered_in as f64 / in_domain as f64
            },
            group_coverage: groups.values().filter(|all| **all).count() as f64 / group_count as f64,
            mean_half_width: width / n,
        })
    }

    /// The error term of an answer: the reported value's error against the
    /// reference, as a calibrated method term at the interval's nominal
    /// coverage. In domain its status is unverified (the query's
    /// exchangeability with the calibration groups is assumed, not shown);
    /// out of domain it is out-of-domain, with the failed checks as reasons.
    #[must_use]
    pub fn error_term(&self, answer: &Correction) -> ErrorTerm {
        let stored = &self.stored;
        let mut term = ErrorTerm::asymmetric(
            TermKind::Method,
            (answer.value - answer.lower).max(0.0),
            (answer.upper - answer.value).max(0.0),
            ConfidenceBasis::Calibrated,
        );
        term.coverage = Some(answer.coverage);
        term.source = Some(format!(
            "{IMPLEMENTATION} {}: {} of {} at {} against {}, split-conformal on {} records of \
             held-out groups{}",
            &self.hash[..8],
            if answer.applied {
                "GP residual correction"
            } else {
                "uncorrected base model (correction withheld)"
            },
            stored.stamp.model,
            stored.stamp.level,
            stored.provenance.dataset,
            stored.calibration.len(),
            if answer.applied {
                ""
            } else {
                "; out of domain"
            },
        ));
        let (status, mut reasons, estimator) = if answer.applied {
            (
                CalibrationStatus::Unverified,
                vec![
                    "inside the domain: elements seen, features in range, inside the GP \
                     envelope"
                        .to_string(),
                ],
                stored.interval.interval_record.clone(),
            )
        } else {
            (
                CalibrationStatus::OutOfDomain,
                answer.domain.reasons(),
                stored.base_interval.record.clone(),
            )
        };
        reasons.push(
            "marginal coverage assumes the molecule is exchangeable with the calibration \
             groups' records; not established"
                .into(),
        );
        reasons.push(format!(
            "valid only for {} at {}; refused at any other stamp",
            stored.stamp.model, stored.stamp.level
        ));
        term.calibration = Some(CalibrationInfo {
            split_artifact: None,
            estimator: Some(estimator),
            dataset: Some(stored.provenance.dataset.clone()),
            model: format!("{} at {}", stored.stamp.model, stored.stamp.level),
            reference: stored.provenance.reference.clone(),
            quantity: stored.stamp.quantity.clone(),
            sample_count: stored.calibration.len(),
            nominal_coverage: answer.coverage,
            status,
            reasons,
        });
        term
    }
}

fn refuse_stamp(trained: &Stamp, asked: &Stamp) -> Result<()> {
    let differing = trained.mismatches(asked);
    if differing.is_empty() {
        return Ok(());
    }
    Err(QError::Unsupported {
        what: format!(
            "a residual model trained for {} at {} applied with a different {}",
            trained.model,
            trained.level,
            differing.join(", ")
        ),
        hint: Some(
            "the trained parameters are valid only at the level, settings, engine and feature \
             list they were trained at; train a model at this stamp or run without the \
             correction"
                .into(),
        ),
    })
}

#[cfg(test)]
mod tests;
