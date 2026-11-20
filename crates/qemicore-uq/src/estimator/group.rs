//! Training-only bias and held-out calibration with one score per declared group.
//!
//! A group's score is its largest member score, so an interval that covers the
//! score covers **every** member of that group at once. The split-conformal
//! lower bound then holds for whole groups: it is **marginal**, conditional on
//! training, when calibration and future *groups* are exchangeable. Members of
//! one group may depend on each other arbitrarily.
//!
//! Nothing here establishes that premise. Group labels are caller declarations;
//! dependence shared **across** groups (one species entering many reactions,
//! duplicated geometries under new labels, selection using calibration outcomes,
//! domain shift) is neither detected nor corrected. With singleton groups the
//! numbers are those of [`super::split`], bit for bit. No chemistry classifier
//! or job certificate is added, and existing estimators are unchanged.

use std::collections::{BTreeMap, BTreeSet};

use super::{
    Ctx, ErrorEstimator, Identity, Prediction, Request, ResidualUnits, Result, invalid, rounded,
    text,
};
use qemicore_common::hash::content_hash;
use qemicore_tensor::workspace::Reservation;
use serde::Serialize;

/// Version of the native group-level estimator and its exact-binary rank rule.
pub const IMPLEMENTATION: &str = "native-group-split-conformal/1";
const MAX_OBSERVATIONS: usize = 1_048_576;
const MAX_METADATA: usize = 1_048_576;

/// One identified computed-minus-reference observation and its declared group.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Observation<'a> {
    /// Stable observation identity, unique across both splits.
    pub id: &'a str,
    /// Declared dependency group, compared byte for byte (case included); a
    /// label may not appear in both splits or carry surrounding whitespace.
    pub group: &'a str,
    /// Finite residual in the source's declared unit.
    pub residual: f64,
}

/// Caller-retained grouped observations and declared domain; nothing is split
/// or grouped automatically.
///
/// The caller must choose groups and splits without inspecting calibration
/// outcomes and must justify exchangeability **of groups** before reading the
/// nominal coverage predictively. Metadata are assertions, not authentication
/// of engine execution, reference accuracy, chemical class or independence.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Source<'a> {
    /// Observations used only to fit the median bias.
    pub training: &'a [Observation<'a>],
    /// Held-out observations; each declared group contributes one score.
    pub calibration: &'a [Observation<'a>],
    /// Dataset identity.
    pub dataset: &'a str,
    /// Version of the engine that supplied the residuals.
    pub engine: &'a str,
    /// Computed method name; requests match case-insensitively.
    pub method: &'a str,
    /// Exact resolved basis key.
    pub basis: &'a str,
    /// Reference used for both splits.
    pub reference: &'a str,
    /// Observable compared in both splits.
    pub quantity: &'a str,
    /// Declared population, not an inferred molecular class.
    pub system_class: &'a str,
    /// Common residual units.
    pub units: ResidualUnits,
}

/// Immutable borrowed group-level model, usable through [`super::estimate`].
///
/// Input arrays remain caller-owned. Validation/prediction scratch is admitted
/// and released; returned fixed-size summary/identity metadata are caller-owned,
/// following the observation-level estimator's storage convention.
#[derive(Debug)]
pub struct GroupSplitEstimator<'a> {
    source: Source<'a>,
    identity: Identity,
    median: f64,
    groups: usize,
}

impl<'a> GroupSplitEstimator<'a> {
    /// Validate the grouped split, fit the training bias and bind every
    /// observation, group label and metadata item into the model identity.
    ///
    /// # Errors
    /// Refuses empty/oversized splits, nonfinite data, repeated identities, a
    /// group present in both splits, a group label with surrounding whitespace,
    /// overflowing centered scores, invalid metadata, exhaustion or
    /// cancellation. No observation is dropped.
    pub fn new(ctx: &Ctx, source: Source<'a>) -> Result<Self> {
        ctx.check_cancelled()?;
        let bytes = validation_bytes(ctx, source)?;
        let _memory = Reservation::new(ctx, bytes)?;
        let mut identities = BTreeSet::new();
        for observation in source.training.iter().chain(source.calibration) {
            ctx.check_cancelled()?;
            if !observation.residual.is_finite() || !identities.insert(observation.id) {
                return Err(invalid(
                    "nonfinite residual or repeated identity within/across splits",
                ));
            }
            // Labels are compared byte for byte. One that differs from another
            // only by surrounding whitespace would add a group and raise the
            // rank's sample without saying so.
            if observation.group != observation.group.trim() {
                return Err(invalid("group label has leading or trailing whitespace"));
            }
        }
        let training: BTreeSet<&str> = source.training.iter().map(|row| row.group).collect();
        let mut calibration = BTreeSet::new();
        for observation in source.calibration {
            ctx.check_cancelled()?;
            if training.contains(observation.group) {
                return Err(invalid(
                    "declared group appears in both training and calibration",
                ));
            }
            calibration.insert(observation.group);
        }
        // The same bias arithmetic as the observation-level estimator, so that
        // singleton groups reproduce it exactly.
        let mut values: Vec<f64> = source.training.iter().map(|row| row.residual).collect();
        values.sort_by(f64::total_cmp);
        ctx.check_cancelled()?;
        let upper = values[values.len() / 2];
        let median = if values.len() % 2 == 1 {
            upper
        } else {
            let lower = values[values.len() / 2 - 1];
            let sum = lower + upper;
            if sum.is_finite() {
                0.5 * sum
            } else {
                0.5 * lower + 0.5 * upper
            }
        };
        for observation in source.calibration {
            ctx.check_cancelled()?;
            if !(observation.residual - median).is_finite() {
                return Err(invalid(
                    "held-out score overflows; no observations were dropped",
                ));
            }
        }
        let model_hash =
            content_hash(&(IMPLEMENTATION, source), "group-split-error-model/1")?.to_string();
        ctx.check_cancelled()?;
        Ok(Self {
            source,
            median,
            groups: calibration.len(),
            identity: Identity {
                implementation: IMPLEMENTATION.into(),
                model_hash,
            },
        })
    }

    /// Number of distinct calibration groups: the sample that sets the rank.
    #[must_use]
    pub fn calibration_groups(&self) -> usize {
        self.groups
    }

    /// Matching request at an explicit nominal coverage (validated on dispatch).
    #[must_use]
    pub fn request(&self, coverage: f64) -> Request {
        Request {
            method: self.source.method.to_ascii_uppercase(),
            basis: self.source.basis.into(),
            quantity: self.source.quantity.into(),
            system_class: self.source.system_class.into(),
            units: self.source.units,
            coverage,
        }
    }

    fn validate(&self, request: &Request) -> Result<usize> {
        super::validate_request(request)?;
        if !request.method.eq_ignore_ascii_case(self.source.method)
            || request.basis != self.source.basis
            || request.quantity != self.source.quantity
            || request.system_class != self.source.system_class
            || request.units != self.source.units
        {
            return Err(invalid(
                "group split request does not match the declared domain and units",
            ));
        }
        group_rank(request.coverage, self.groups)
    }
}

impl ErrorEstimator for GroupSplitEstimator<'_> {
    fn identity(&self) -> &Identity {
        &self.identity
    }

    fn workspace_bytes(&self, request: &Request) -> Result<u64> {
        self.validate(request)?;
        // Group-score map nodes, sorted group scores and bounded returned metadata.
        rounded(self.source.calibration.len() as u64 * 96 + (1 << 20))
    }

    fn predict(&self, ctx: &Ctx, request: &Request) -> Result<Prediction> {
        ctx.check_cancelled()?;
        let rank = self.validate(request)?;
        let _memory = Reservation::new(ctx, self.workspace_bytes(request)?)?;
        // Label order makes the reduction independent of observation order.
        let mut largest: BTreeMap<&str, f64> = BTreeMap::new();
        for observation in self.source.calibration {
            ctx.check_cancelled()?;
            let score = (observation.residual - self.median).abs();
            let entry = largest.entry(observation.group).or_insert(score);
            if score > *entry {
                *entry = score;
            }
        }
        let mut scores: Vec<f64> = largest.into_values().collect();
        scores.sort_by(f64::total_cmp);
        ctx.check_cancelled()?;
        let half_width = scores[rank - 1];
        if !(self.median + half_width).is_finite() || !(half_width - self.median).is_finite() {
            return Err(invalid("group split interval endpoint overflows"));
        }
        Ok(Prediction {
            request: request.clone(),
            dataset: self.source.dataset.into(),
            reference: self.source.reference.into(),
            sample_count: self.groups,
            median: self.median,
            half_width,
            rationale: format!(
                "Native group split-conformal interval: {} training observations fit the bias; {} held-out observations in {} declared groups give one largest score per group, rank {rank}. The sample count is groups, not observations. Marginal nominal coverage is for every member of a new group at once and requires calibration/future groups to be exchangeable conditional on training; group labels are declarations and dependence shared across groups is not addressed. Benchmark only; no job coverage certified.",
                self.source.training.len(),
                self.source.calibration.len(),
                self.groups,
            ),
        })
    }
}

/// Exact ceil(c(G+1)) over G calibration groups for the supplied binary f64,
/// without an epsilon or floating-point multiplication: the observation-level
/// rule of [`super::split`], applied to the number of groups. Binary 0.9 is
/// just above 9/10, so nine groups cannot support it (ten can). A rank beyond
/// G would need an infinite half-width and is refused.
fn group_rank(coverage: f64, groups: usize) -> Result<usize> {
    if !(coverage > 0.0 && coverage < 1.0) || groups == 0 || groups > MAX_OBSERVATIONS {
        return Err(invalid(
            "invalid group split coverage or calibration group count",
        ));
    }
    let bits = coverage.to_bits();
    let exponent = (bits >> 52) & 0x7ff;
    let fraction = bits & ((1_u64 << 52) - 1);
    let (significand, shift) = if exponent == 0 {
        (fraction, 1074)
    } else {
        (fraction | (1_u64 << 52), 1075 - exponent)
    };
    let numerator = u128::from(significand) * (groups as u128 + 1);
    // The bounded numerator has at most 74 bits, so a larger denominator
    // implies a strictly positive quotient below one, whose ceiling is one.
    let rank = if shift >= 128 {
        1
    } else {
        numerator.div_ceil(1_u128 << shift)
    };
    let rank = usize::try_from(rank).map_err(|_| invalid("group split quantile rank overflow"))?;
    if rank > groups {
        return Err(invalid(
            "calibration groups cannot support a finite interval at this coverage",
        ));
    }
    Ok(rank)
}

fn validation_bytes(ctx: &Ctx, source: Source<'_>) -> Result<u64> {
    let count = source
        .training
        .len()
        .saturating_add(source.calibration.len());
    if source.training.is_empty() || source.calibration.is_empty() || count > MAX_OBSERVATIONS {
        return Err(invalid(
            "group split requires two nonempty samples with at most 1048576 total observations",
        ));
    }
    let mut metadata = 0_usize;
    for value in [
        source.dataset,
        source.engine,
        source.method,
        source.basis,
        source.reference,
        source.quantity,
        source.system_class,
    ]
    .into_iter()
    .chain(
        source
            .training
            .iter()
            .chain(source.calibration)
            .flat_map(|row| [row.id, row.group]),
    ) {
        ctx.check_cancelled()?;
        text(value, 1024)?;
        metadata = metadata.saturating_add(value.len());
        if metadata > MAX_METADATA {
            return Err(invalid("group split metadata exceeds one MiB"));
        }
    }
    // Identity and group set nodes, training sort, canonical JSON/hash scratch
    // (escaped text included) and fixed metadata. Inputs are borrowed, not copied.
    rounded(count as u64 * 384 + metadata as u64 * 16 + (1 << 20))
}

#[cfg(test)]
mod tests;
