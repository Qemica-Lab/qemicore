//! Training-only bias and held-out absolute-score calibration.
//!
//! The split-conformal lower coverage bound is **marginal**, conditional on
//! training, when calibration and future scores are exchangeable. Distinct
//! observation names do not prove that premise: related reactions, duplicated
//! geometries under new names, selection using calibration outcomes, and domain
//! shift can invalidate it. No chemistry classifier or job certificate is added.
//! Existing empirical calibrations and workflow selection are unchanged.

use super::{
    Ctx, ErrorEstimator, Identity, Prediction, Request, ResidualUnits, Result, invalid, rounded,
    text,
};
use qemicore_common::hash::content_hash;
use qemicore_tensor::workspace::Reservation;
use serde::Serialize;

/// Version of the native split-conformal estimator and exact-binary rank rule.
pub const IMPLEMENTATION: &str = "native-split-conformal/1";
const MAX_OBSERVATIONS: usize = 1_048_576;
const MAX_METADATA: usize = 1_048_576;

/// One explicitly identified computed-minus-reference observation.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Observation<'a> {
    /// Stable observation identity, unique across both splits.
    pub id: &'a str,
    /// Finite residual in the source's declared unit.
    pub residual: f64,
}

/// Caller-retained observations and declared domain, with no automatic splitting.
///
/// The caller must choose the split without inspecting calibration outcomes,
/// prevent related-observation leakage and justify exchangeability before
/// interpreting nominal coverage predictively. Metadata are assertions, not
/// authentication of engine execution, reference accuracy or chemical class.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Source<'a> {
    /// Observations used only to fit the median bias.
    pub training: &'a [Observation<'a>],
    /// Distinct held-out observations used only to size the score interval.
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

/// Immutable borrowed split model, usable through [`super::estimate`].
///
/// Input arrays remain caller-owned. Validation/prediction scratch is admitted
/// and released; returned fixed-size summary/identity metadata are caller-owned,
/// following the existing empirical estimator's storage convention.
#[derive(Debug)]
pub struct SplitEstimator<'a> {
    source: Source<'a>,
    identity: Identity,
    median: f64,
}

impl<'a> SplitEstimator<'a> {
    /// Validate the split, fit training bias and bind all observations/metadata.
    ///
    /// # Errors
    /// Refuses empty/oversized splits, nonfinite data, repeated identities,
    /// overflowing centered scores, invalid metadata, exhaustion or cancellation.
    pub fn new(ctx: &Ctx, source: Source<'a>) -> Result<Self> {
        ctx.check_cancelled()?;
        let bytes = validation_bytes(ctx, source)?;
        let _memory = Reservation::new(ctx, bytes)?;
        let mut identities = std::collections::BTreeSet::new();
        for observation in source.training.iter().chain(source.calibration) {
            ctx.check_cancelled()?;
            if !observation.residual.is_finite() || !identities.insert(observation.id) {
                return Err(invalid(
                    "nonfinite residual or repeated identity within/across splits",
                ));
            }
        }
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
            content_hash(&(IMPLEMENTATION, source), "split-error-model/1")?.to_string();
        ctx.check_cancelled()?;
        Ok(Self {
            source,
            median,
            identity: Identity {
                implementation: IMPLEMENTATION.into(),
                model_hash,
            },
        })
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
                "split request does not match the declared domain and units",
            ));
        }
        quantile_rank(request.coverage, self.source.calibration.len())
    }
}

impl ErrorEstimator for SplitEstimator<'_> {
    fn identity(&self) -> &Identity {
        &self.identity
    }

    fn workspace_bytes(&self, request: &Request) -> Result<u64> {
        self.validate(request)?;
        // Scores, stable-sort scratch, and bounded returned metadata.
        rounded(self.source.calibration.len() as u64 * 32 + (1 << 20))
    }

    fn predict(&self, ctx: &Ctx, request: &Request) -> Result<Prediction> {
        ctx.check_cancelled()?;
        let rank = self.validate(request)?;
        let _memory = Reservation::new(ctx, self.workspace_bytes(request)?)?;
        let mut scores = Vec::with_capacity(self.source.calibration.len());
        for observation in self.source.calibration {
            ctx.check_cancelled()?;
            scores.push((observation.residual - self.median).abs());
        }
        scores.sort_by(f64::total_cmp);
        ctx.check_cancelled()?;
        let half_width = scores[rank - 1];
        if !(self.median + half_width).is_finite() || !(half_width - self.median).is_finite() {
            return Err(invalid("split interval endpoint overflows"));
        }
        Ok(Prediction {
            request: request.clone(),
            dataset: self.source.dataset.into(),
            reference: self.source.reference.into(),
            sample_count: self.source.calibration.len(),
            median: self.median,
            half_width,
            rationale: format!(
                "Native split-conformal interval: {} training observations fit the bias; {} distinct held-out observations set score rank {rank}. Marginal nominal coverage requires calibration/future score exchangeability conditional on training, not established by identity checks or class labels. Benchmark only; no job coverage certified.",
                self.source.training.len(),
                self.source.calibration.len(),
            ),
        })
    }
}

/// Exact ceil(c(n+1)) for the supplied binary f64, without an epsilon or
/// floating-point multiplication. In particular, binary 0.9 is just above 9/10:
/// nine calibration observations cannot support it (ten can). Legacy empirical
/// rounding is deliberately unchanged. Infinite-width quantiles are refused.
fn quantile_rank(coverage: f64, n: usize) -> Result<usize> {
    if !(coverage > 0.0 && coverage < 1.0) || n == 0 || n > MAX_OBSERVATIONS {
        return Err(invalid(
            "invalid split coverage or calibration sample count",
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
    let numerator = u128::from(significand) * (n as u128 + 1);
    // The bounded numerator has at most 74 bits, so a larger denominator
    // implies a strictly positive quotient below one, whose ceiling is one.
    let rank = if shift >= 128 {
        1
    } else {
        numerator.div_ceil(1_u128 << shift)
    };
    let rank = usize::try_from(rank).map_err(|_| invalid("split quantile rank overflow"))?;
    if rank > n {
        return Err(invalid(
            "calibration sample cannot support a finite interval at this coverage",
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
            "split requires two nonempty samples with at most 1048576 total observations",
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
            .map(|row| row.id),
    ) {
        ctx.check_cancelled()?;
        text(value, 1024)?;
        metadata = metadata.saturating_add(value.len());
        if metadata > MAX_METADATA {
            return Err(invalid("split metadata exceeds one MiB"));
        }
    }
    // BTreeSet nodes, training sort, canonical JSON/hash scratch (escaped text
    // included) and fixed metadata. Both inputs are borrowed, not copied.
    rounded(count as u64 * 256 + metadata as u64 * 16 + (1 << 20))
}

#[cfg(test)]
mod tests;
