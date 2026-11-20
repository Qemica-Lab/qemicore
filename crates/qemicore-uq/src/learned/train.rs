//! Training a learned rung from the engine's own records, on this machine.
//!
//! # Local-first
//!
//! A model learns from the user's results, on the user's hardware.
//! [`run`] takes plain [`Record`]s (a descriptor, the energy at the cheap
//! level and at the expensive one, optionally both gradients and the
//! descriptor's Jacobian) and returns a [`LearnedRung`]. It reads no file,
//! opens no socket and calls no other program; the records are whatever the
//! caller harvested from its own result store.
//!
//! # The split
//!
//! Training and held-out records must be separated without looking at any
//! energy, and the separation must be reproducible and stated. Each record
//! has a content hash over everything but its name. Its ordering key is the
//! hash of `(seed, record hash)`; the records are sorted by key, the first
//! `round(fraction·n)` are held out and the rest train, in key order. So the
//! split is a pure function of the seed and of the records' contents: the
//! same records in another order give the same rung, bit for bit, and one
//! record added or removed does not move any other across the split except
//! at the boundary.
//!
//! Two records with the same content under different names are refused. One
//! of them could land on each side of the split, and a held-out record that
//! is a training record measures nothing.
//!
//! What the split cannot do is know that two *different* records are
//! related: neighbouring frames of one trajectory, or the same molecule at
//! two nearly equal geometries. Split across the two sides they make the
//! held-out errors smaller than a new molecule's would be. Choosing records
//! that are exchangeable with the jobs the rung will see is the caller's
//! responsibility, and the model card says so.
//!
//! # Gradients
//!
//! With [`Settings::gradients`] set, a record's gradients become derivative
//! observations: component `c` of `∇_R E_high − ∇_R E_low` is the value of
//! `J_c·∇ₓΔ`, `J_c` being row `c` of the record's Jacobian `∂x/∂R`. A row
//! whose norm is below [`DIRECTION_FLOOR`] times the largest row norm in the
//! training set observes nothing about a function of the descriptor (a force
//! component perpendicular to a diatomic's axis, for instance) and is not
//! used; the number of such rows is recorded in the rung, not hidden.
//!
//! # Forces and exchangeability
//!
//! When every held-out record carries gradients, the force interval is
//! measured on them ([`super::forces::run`]) whatever [`Settings::gradients`]
//! says, since held-out data are never fitted. With [`Settings::exchange`]
//! the held-out descriptors are stored for the nearest-neighbour test of
//! [`super::exchange`] at level `1 − keep`, which every held-out set the
//! envelope accepts can reach. Neither is written to the file when it is
//! not made, so a rung without them has the content and hash it had before
//! they existed.

use std::collections::{BTreeMap, BTreeSet};

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_common::hash::content_hash;
use serde::{Deserialize, Serialize};

use super::calibrate::{self, Domain, Held};
use super::descriptor::Contract;
use super::exchange;
use super::forces::{self, ForceCalibration, HeldGradient};
use super::rung::{IMPLEMENTATION, LearnedRung, Model, Split, Summary};
use super::{MAX_OBSERVATIONS, MAX_RECORDS, gp, invalid, kernel, text, too_large};

/// Name and version of the splitting rule.
pub const SPLIT_RULE: &str = "record-hash-order/1";
/// Default fraction of the records held out.
pub const HELD_OUT_FRACTION: f64 = 0.3;
/// A Jacobian row shorter than this fraction of the longest is not used as a
/// derivative observation.
pub const DIRECTION_FLOOR: f64 = 1e-8;

/// The gradients of one record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gradients {
    /// `∇_R E_low`, Hartree per Bohr, one entry per Cartesian coordinate.
    pub low: Vec<f64>,
    /// `∇_R E_high`, in the same order.
    pub high: Vec<f64>,
    /// `∂x/∂R`, row-major: one row of descriptor length per coordinate.
    pub jacobian: Vec<f64>,
}

/// One configuration computed at both levels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Record {
    /// A name, unique in the set.
    pub id: String,
    /// The descriptor.
    pub features: Vec<f64>,
    /// Energy at the cheap level, Hartree.
    pub low: f64,
    /// Energy at the expensive level, Hartree.
    pub high: f64,
    /// Gradients at both levels and the descriptor's Jacobian, when known.
    pub gradients: Option<Gradients>,
    /// Atomic numbers present in the configuration.
    pub elements: Vec<u8>,
    /// Number of atoms.
    pub atoms: usize,
}

/// The records, and what they are records of.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingSet {
    /// The levels compared and the population declared.
    pub domain: Domain,
    /// The descriptor every record's features came from.
    pub descriptor: Contract,
    /// The configurations.
    pub records: Vec<Record>,
}

/// How to train.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    /// The model and its hyperparameter search.
    pub gp: gp::Settings,
    /// The interval and the envelope.
    pub calibrate: calibrate::Settings,
    /// Fraction of the records held out, in `(0, 1)`.
    pub held_out_fraction: f64,
    /// Seed of the split.
    pub seed: u64,
    /// Use the records' gradients as derivative observations.
    pub gradients: bool,
    /// Store the held-out descriptors in the rung and test every query's
    /// exchangeability with them at level `1 − keep`
    /// ([`super::exchange`]). Refused past
    /// [`super::exchange::MAX_REFERENCE`] held-out records.
    pub exchange: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            gp: gp::Settings::default(),
            calibrate: calibrate::Settings::default(),
            held_out_fraction: HELD_OUT_FRACTION,
            seed: 0,
            gradients: true,
            exchange: true,
        }
    }
}

/// The content hash of a record: everything but its name.
///
/// # Errors
/// [`qemicore_common::QError::Internal`] if the record cannot be serialised.
pub fn record_hash(record: &Record) -> Result<String> {
    Ok(content_hash(
        &(
            &record.features,
            record.low,
            record.high,
            &record.gradients,
            &record.elements,
            record.atoms,
        ),
        "learned-record/1",
    )?
    .to_hex())
}

/// The split of a record set: indices of the training records and of the
/// held-out ones, each in key order.
///
/// # Errors
/// [`qemicore_common::QError::InvalidInput`] for fewer than two records, a fraction outside
/// `(0, 1)`, or two records with the same content; and cancellation.
pub fn split(
    ctx: &Ctx,
    records: &[Record],
    held_out_fraction: f64,
    seed: u64,
) -> Result<(Vec<usize>, Vec<usize>)> {
    Ok(partition(ctx, records, held_out_fraction, seed)?.0)
}

type Partition = ((Vec<usize>, Vec<usize>), Vec<String>);

fn partition(
    ctx: &Ctx,
    records: &[Record],
    held_out_fraction: f64,
    seed: u64,
) -> Result<Partition> {
    if !(held_out_fraction.is_finite() && held_out_fraction > 0.0 && held_out_fraction < 1.0) {
        return Err(invalid(
            "settings.held_out_fraction",
            format!("{held_out_fraction}; it must lie strictly between zero and one"),
        ));
    }
    if records.len() < 2 {
        return Err(invalid(
            "records",
            "fewer than two records: one must train and one must be held out",
        ));
    }
    let mut hashes = Vec::with_capacity(records.len());
    let mut seen = BTreeMap::new();
    let mut keyed = Vec::with_capacity(records.len());
    for (index, record) in records.iter().enumerate() {
        ctx.check_cancelled()?;
        let hash = record_hash(record)?;
        if let Some(earlier) = seen.insert(hash.clone(), index) {
            return Err(invalid(
                "records",
                format!(
                    "records {:?} and {:?} have the same content: a held-out record that is \
                     also a training record measures nothing",
                    records[earlier].id, record.id
                ),
            ));
        }
        keyed.push((
            content_hash(&(seed, &hash), "learned-split/1")?.to_hex(),
            index,
        ));
        hashes.push(hash);
    }
    keyed.sort();
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let held_count =
        ((held_out_fraction * records.len() as f64).round() as usize).clamp(1, records.len() - 1);
    let held = keyed[..held_count].iter().map(|entry| entry.1).collect();
    let training = keyed[held_count..].iter().map(|entry| entry.1).collect();
    Ok(((training, held), hashes))
}

/// Split, fit, calibrate and assemble a learned rung.
///
/// # Errors
/// [`qemicore_common::QError::InvalidInput`] for a malformed domain, descriptor or record
/// (wrong feature length, non-finite number, repeated name, no elements,
/// ragged gradients), repeated content, and everything [`gp::run`] and
/// [`calibrate::run`] refuse, **including a held-out set too small for the
/// requested coverage**; [`qemicore_common::QError::Unsupported`] past [`MAX_RECORDS`]
/// records or [`MAX_OBSERVATIONS`] observations, the latter counting
/// `n(1 + m)` for `n` training configurations with `m` gradient components
/// each; [`qemicore_common::QError::MemoryExceeded`] and [`qemicore_common::QError::Cancelled`] from the
/// context.
pub fn run(ctx: &Ctx, set: &TrainingSet, settings: &Settings) -> Result<LearnedRung> {
    ctx.check_cancelled()?;
    set.domain.validate()?;
    set.descriptor.validate()?;
    let d = set.descriptor.length;
    if set.records.len() > MAX_RECORDS {
        return Err(too_large(format!(
            "{} records; the ceiling is {MAX_RECORDS}",
            set.records.len()
        )));
    }
    let mut names = BTreeSet::new();
    for record in &set.records {
        ctx.check_cancelled()?;
        check(record, d)?;
        if !names.insert(record.id.as_str()) {
            return Err(invalid(
                "records",
                format!("the name {:?} is used by two records", record.id),
            ));
        }
    }
    let ((training, held), hashes) =
        partition(ctx, &set.records, settings.held_out_fraction, settings.seed)?;

    let Derivatives {
        directions,
        values: derivatives,
        used,
        unused,
    } = derivative_observations(ctx, set, &training, settings.gradients)?;
    let observations = training.len().saturating_add(used);
    if observations > MAX_OBSERVATIONS {
        return Err(too_large(format!(
            "{} training configurations with {used} gradient observations: {observations} \
             observations against a ceiling of {MAX_OBSERVATIONS}",
            training.len()
        )));
    }

    let points: Vec<gp::Point<'_>> = training
        .iter()
        .enumerate()
        .map(|(position, &index)| gp::Point {
            features: &set.records[index].features,
            value: set.records[index].high - set.records[index].low,
            directions: &directions[position],
            derivatives: &derivatives[position],
        })
        .collect();
    let fit = gp::run(&ctx.child("fit"), &points, &settings.gp)?;

    let training_ids: Vec<&str> = training
        .iter()
        .map(|&index| set.records[index].id.as_str())
        .collect();
    let held_records: Vec<Held<'_>> = held
        .iter()
        .map(|&index| Held {
            id: &set.records[index].id,
            features: &set.records[index].features,
            reference: set.records[index].high - set.records[index].low,
        })
        .collect();
    let calibration = calibrate::run(
        &ctx.child("calibrate"),
        &fit,
        &set.domain,
        &training_ids,
        &held_records,
        &settings.calibrate,
    )?;

    let forces = held_gradients(ctx, set, &held, &fit, &calibration, settings)?;
    let exchange = held_descriptors(ctx, set, &held, settings)?;
    let summary = summarise(set, &training, &held, &hashes, used, unused)?;
    LearnedRung::new(
        ctx,
        Model {
            implementation: IMPLEMENTATION.into(),
            domain: set.domain.clone(),
            descriptor: set.descriptor.clone(),
            fit,
            training: summary,
            calibration,
            split: Split {
                seed: settings.seed,
                held_out_fraction: settings.held_out_fraction,
                rule: SPLIT_RULE.into(),
            },
            forces,
            exchange,
        },
    )
}

/// The exchangeability reference of the held-out records, when asked for.
fn held_descriptors(
    ctx: &Ctx,
    set: &TrainingSet,
    held: &[usize],
    settings: &Settings,
) -> Result<Option<exchange::Reference>> {
    if !settings.exchange {
        return Ok(None);
    }
    let d = set.descriptor.length;
    let mut features = Vec::with_capacity(held.len() * d);
    for &index in held {
        features.extend_from_slice(&set.records[index].features);
    }
    let prepared = exchange::run(
        &ctx.child("exchange"),
        &features,
        d,
        1.0 - settings.calibrate.keep,
    )?;
    Ok(Some(prepared.reference().clone()))
}

/// The force interval, when every held-out record carries gradients.
fn held_gradients(
    ctx: &Ctx,
    set: &TrainingSet,
    held: &[usize],
    fit: &gp::Fit,
    calibration: &calibrate::Calibration,
    settings: &Settings,
) -> Result<Option<ForceCalibration>> {
    let mut records = Vec::with_capacity(held.len());
    let mut references = Vec::with_capacity(held.len());
    for &index in held {
        let record = &set.records[index];
        let Some(gradients) = &record.gradients else {
            return Ok(None);
        };
        references.push(
            gradients
                .high
                .iter()
                .zip(&gradients.low)
                .map(|(high, low)| high - low)
                .collect::<Vec<f64>>(),
        );
        records.push((record, gradients));
    }
    let held: Vec<HeldGradient<'_>> = records
        .iter()
        .zip(&references)
        .map(|((record, gradients), reference)| HeldGradient {
            id: &record.id,
            features: &record.features,
            jacobian: &gradients.jacobian,
            reference,
        })
        .collect();
    forces::run(
        &ctx.child("forces"),
        fit,
        calibration,
        &set.domain,
        &held,
        settings.calibrate.coverage,
    )
    .map(Some)
}

/// The derivative observations of the training records, in training order.
struct Derivatives {
    directions: Vec<Vec<f64>>,
    values: Vec<Vec<f64>>,
    used: usize,
    unused: usize,
}

/// Turn the training records' gradients into derivative observations,
/// leaving out the rows that observe nothing.
fn derivative_observations(
    ctx: &Ctx,
    set: &TrainingSet,
    training: &[usize],
    enabled: bool,
) -> Result<Derivatives> {
    let d = set.descriptor.length;
    let squares = |record: &Record| -> Vec<f64> {
        record
            .gradients
            .as_ref()
            .map_or_else(Vec::new, |gradients| {
                gradients
                    .jacobian
                    .chunks_exact(d)
                    .map(|direction| kernel::dot(direction, direction))
                    .collect()
            })
    };
    // The largest Jacobian row in the training set sets the floor below
    // which a row observes nothing.
    let mut longest = 0.0_f64;
    if enabled {
        for &index in training {
            for square in squares(&set.records[index]) {
                longest = longest.max(square);
            }
        }
    }
    let floor = DIRECTION_FLOOR * DIRECTION_FLOOR * longest;

    let mut found = Derivatives {
        directions: Vec::with_capacity(training.len()),
        values: Vec::with_capacity(training.len()),
        used: 0,
        unused: 0,
    };
    for &index in training {
        ctx.check_cancelled()?;
        let record = &set.records[index];
        let (mut direction, mut value) = (Vec::new(), Vec::new());
        if enabled && let Some(gradients) = &record.gradients {
            for (component, square) in squares(record).into_iter().enumerate() {
                if square <= floor {
                    found.unused += 1;
                    continue;
                }
                direction
                    .extend_from_slice(&gradients.jacobian[component * d..(component + 1) * d]);
                value.push(gradients.high[component] - gradients.low[component]);
                found.used += 1;
            }
        }
        found.directions.push(direction);
        found.values.push(value);
    }
    Ok(found)
}

/// Refuse a malformed record.
fn check(record: &Record, d: usize) -> Result<()> {
    text("records.id", &record.id)?;
    let refuse = |message: String| Err(invalid("records", format!("{:?}: {message}", record.id)));
    if record.features.len() != d {
        return refuse(format!(
            "a descriptor of length {} where the set declares {d}",
            record.features.len()
        ));
    }
    if !(record.low.is_finite()
        && record.high.is_finite()
        && (record.high - record.low).is_finite()
        && record.features.iter().all(|value| value.is_finite()))
    {
        return refuse(
            "a non-finite energy or feature; a failed calculation cannot be a record".into(),
        );
    }
    if record.atoms == 0
        || record.elements.is_empty()
        || record.elements.iter().any(|z| !(1..=118).contains(z))
    {
        return refuse(
            "a record states its atom count and the atomic numbers it contains, each between \
             1 and 118"
                .into(),
        );
    }
    if let Some(gradients) = &record.gradients {
        let m = gradients.low.len();
        if gradients.high.len() != m || gradients.jacobian.len() != m * d {
            return refuse(format!(
                "{m} low-level gradient components, {} high-level ones and {} Jacobian \
                 entries; expected equal counts and {} entries",
                gradients.high.len(),
                gradients.jacobian.len(),
                m * d
            ));
        }
        if !gradients
            .low
            .iter()
            .chain(&gradients.high)
            .chain(&gradients.jacobian)
            .all(|value| value.is_finite())
        {
            return refuse("a non-finite gradient or Jacobian entry".into());
        }
    }
    Ok(())
}

fn summarise(
    set: &TrainingSet,
    training: &[usize],
    held: &[usize],
    hashes: &[String],
    used: usize,
    unused: usize,
) -> Result<Summary> {
    let d = set.descriptor.length;
    let mut elements = BTreeSet::new();
    let mut atoms = (usize::MAX, 0);
    let mut feature_min = vec![f64::INFINITY; d];
    let mut feature_max = vec![f64::NEG_INFINITY; d];
    let mut target = (f64::INFINITY, f64::NEG_INFINITY);
    for &index in training {
        let record = &set.records[index];
        elements.extend(record.elements.iter().copied());
        atoms = (atoms.0.min(record.atoms), atoms.1.max(record.atoms));
        for (feature, value) in record.features.iter().enumerate() {
            feature_min[feature] = feature_min[feature].min(*value);
            feature_max[feature] = feature_max[feature].max(*value);
        }
        let delta = record.high - record.low;
        target = (target.0.min(delta), target.1.max(delta));
    }
    let hash_of = |indices: &[usize], tag: &str| -> Result<String> {
        let mut members: Vec<&str> = indices
            .iter()
            .map(|&index| hashes[index].as_str())
            .collect();
        members.sort_unstable();
        Ok(content_hash(&members, tag)?.to_hex())
    };
    Ok(Summary {
        count: training.len(),
        derivative_observations: used,
        unused_derivative_rows: unused,
        elements: elements.into_iter().collect(),
        atoms,
        feature_min,
        feature_max,
        target,
        records_hash: hash_of(training, "learned-records/1")?,
        held_out_hash: hash_of(held, "learned-records/1")?,
    })
}
