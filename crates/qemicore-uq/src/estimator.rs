//! Recorded, quantity-aware error estimation with a native empirical default.
//! These are benchmark statistics. Neither matching a class label nor SCF
//! convergence proves exchangeability or transfers nominal coverage to a job.
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    hash::content_hash,
    schema::error_term::{
        CalibrationInfo, CalibrationStatus, ConfidenceBasis, ErrorTerm, EstimatorRecord, TermKind,
    },
    units::Energy,
};
use qemicore_tensor::workspace::Reservation;
use serde::{Deserialize, Serialize};

pub mod empirical;
pub mod group;
pub mod split;
pub use empirical::{EmpiricalEstimator, Source};
pub use group::GroupSplitEstimator;
pub use split::SplitEstimator;

/// Unit of a fitted residual, independent of the output energy unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidualUnits {
    /// An energy difference in Hartree.
    Hartree,
    /// A ratio requiring an explicit energy scale before entering an energy budget.
    Dimensionless,
}

impl ResidualUnits {
    fn name(self) -> &'static str {
        match self {
            Self::Hartree => "hartree",
            Self::Dimensionless => "dimensionless",
        }
    }
}

/// Exact model lookup; a class label is a caller assertion, not a classifier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    /// Method, canonicalized to uppercase.
    pub method: String,
    /// Exact basis key; aliases must be resolved by the caller.
    pub basis: String,
    /// Exact observable description from the calibration.
    pub quantity: String,
    /// Explicit population/domain identifier.
    pub system_class: String,
    /// Unit carried by the residual sample.
    pub units: ResidualUnits,
    /// Requested benchmark coverage, strictly between zero and one.
    pub coverage: f64,
}

/// Stable provider/model identity, fixed for the lifetime of an estimator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Identity {
    /// Versioned implementation identifier.
    pub implementation: String,
    /// Full canonical content hash of model and domain metadata.
    pub model_hash: String,
}

/// Provider output before the dispatch boundary validates and records it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Prediction {
    /// The exact request this prediction answers.
    pub request: Request,
    /// Named embedded or caller-supplied dataset.
    pub dataset: String,
    /// Reference used to form the residuals.
    pub reference: String,
    /// Number of calibration samples that set the rank: observations, or
    /// declared groups for the group-level estimator.
    pub sample_count: usize,
    /// Computed-minus-reference median, in the declared residual unit.
    pub median: f64,
    /// Nonnegative interval half-width, in the same unit.
    pub half_width: f64,
    /// Explanation of the fitted statistic and its limitations.
    pub rationale: String,
}

/// Optional implementations use the same recorded boundary as the native model.
/// No external implementation, learned model or runtime is loaded automatically.
pub trait ErrorEstimator: Send + Sync {
    /// Identity access is cheap and must not mutate the model.
    fn identity(&self) -> &Identity;
    /// Fixed provider scratch requirement; caller-retained model data are additional.
    /// # Errors
    /// Refuses unsupported requests or size overflow without doing numerical work.
    fn workspace_bytes(&self, request: &Request) -> Result<u64>;
    /// Produce a benchmark interval using only the supplied provider memory region.
    /// Callers should use [`estimate`] to obtain checked, recorded output.
    /// # Errors
    /// Propagates unsupported domains, memory exhaustion and cancellation.
    fn predict(&self, ctx: &Ctx, request: &Request) -> Result<Prediction>;
}

/// Checked output, constructible only by the dispatch boundary.
#[derive(Debug, Clone, PartialEq)]
pub struct RecordedEstimate {
    prediction: Prediction,
    record: EstimatorRecord,
}

impl RecordedEstimate {
    /// Raw fitted statistic, with its own units and exact request.
    #[must_use]
    pub fn prediction(&self) -> &Prediction {
        &self.prediction
    }

    /// Automatically captured provider and request identity.
    #[must_use]
    pub fn record(&self) -> &EstimatorRecord {
        &self.record
    }

    /// Convert a raw statistic to a benchmark-only energy term without bias correction.
    /// Dimensionless models require an explicit nonnegative Hartree scale;
    /// Hartree models reject a scale. Job applicability must be assessed separately.
    /// # Errors
    /// Refuses missing/extraneous scales, nonfinite values and arithmetic overflow.
    pub fn energy_term(&self, kind: TermKind, scale: Option<Energy>) -> Result<ErrorTerm> {
        let scale = scale.map(Energy::as_hartree);
        let factor = match (self.prediction.request.units, scale) {
            (ResidualUnits::Hartree, None) => 1.0,
            (ResidualUnits::Dimensionless, Some(value)) if value.is_finite() && value >= 0.0 => {
                value
            }
            _ => {
                return Err(invalid(
                    "residual units require an explicit nonnegative energy scale only for dimensionless models",
                ));
            }
        };
        let interval = crate::Interval {
            median: self.prediction.median,
            half_width: self.prediction.half_width,
            count: self.prediction.sample_count,
            coverage: self.prediction.request.coverage,
        };
        let (minus, plus) = interval.deviations();
        let (minus, plus) = (minus * factor, plus * factor);
        if !minus.is_finite() || !plus.is_finite() {
            return Err(invalid("energy interval overflow"));
        }
        let mut record = self.record.clone();
        record.scale_hartree = scale;
        let mut term = ErrorTerm::asymmetric(kind, minus, plus, ConfidenceBasis::Calibrated);
        term.coverage = Some(interval.coverage);
        term.source = Some(self.prediction.rationale.clone());
        term.calibration = Some(CalibrationInfo {
            split_artifact: None,
            estimator: Some(record),
            dataset: Some(self.prediction.dataset.clone()),
            model: crate::Calibration::key(
                &self.prediction.request.method,
                &self.prediction.request.basis,
            ),
            reference: self.prediction.reference.clone(),
            quantity: self.prediction.request.quantity.clone(),
            sample_count: interval.count,
            nominal_coverage: interval.coverage,
            status: CalibrationStatus::BenchmarkOnly,
            reasons: vec!["benchmark statistics only; no job applicability assessed".into()],
        });
        Ok(term)
    }
}

/// Invoke an estimator with isolated provider memory and boundary-owned provenance.
/// The checked result cannot claim job-level coverage or silently change units,
/// quantity, class, method, basis or requested benchmark coverage.
/// # Errors
/// Rejects malformed requests/outputs, changing identities, admission failure and cancellation.
pub fn estimate(
    ctx: &Ctx,
    estimator: &dyn ErrorEstimator,
    requested: &Request,
) -> Result<RecordedEstimate> {
    ctx.check_cancelled()?;
    validate_request(requested)?;
    let mut request = requested.clone();
    request.method.make_ascii_uppercase();
    let identity = estimator.identity();
    text(identity.implementation.as_str(), 256)?;
    if identity.model_hash.len() != 64
        || !identity.model_hash.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err(invalid(
            "estimator model identity must be a full content hash",
        ));
    }
    let identity = identity.clone();
    let provider_bytes = rounded(estimator.workspace_bytes(&request)?)?;
    let total = provider_bytes
        .checked_add(1 << 20)
        .ok_or_else(|| invalid("estimator workspace overflow"))?;
    let _memory = Reservation::new(ctx, total)?;
    let provider = ctx
        .child("error-estimator")
        .with_memory_limit(provider_bytes);
    let prediction = estimator.predict(&provider, &request);
    ctx.check_cancelled()?;
    let prediction = prediction?;
    if estimator.identity() != &identity {
        return Err(invalid("estimator identity changed during prediction"));
    }
    validate_prediction(&prediction, &request)?;
    let record = EstimatorRecord {
        implementation: identity.implementation,
        model_hash: identity.model_hash,
        request_hash: content_hash(&request, "error-estimator-request/1")?.to_string(),
        system_class: request.system_class,
        residual_units: request.units.name().into(),
        requested_coverage: request.coverage,
        scale_hartree: None,
    };
    Ok(RecordedEstimate { prediction, record })
}

fn validate_request(request: &Request) -> Result<()> {
    for value in [
        &request.method,
        &request.basis,
        &request.quantity,
        &request.system_class,
    ] {
        text(value, 1024)?;
    }
    if !(request.coverage.is_finite() && request.coverage > 0.0 && request.coverage < 1.0) {
        return Err(invalid(
            "benchmark coverage must be strictly between zero and one",
        ));
    }
    Ok(())
}

fn validate_prediction(prediction: &Prediction, request: &Request) -> Result<()> {
    if prediction.request != *request
        || !prediction.median.is_finite()
        || !prediction.half_width.is_finite()
        || prediction.half_width < 0.0
        || prediction.sample_count < crate::conformal::minimum_sample(request.coverage)
        || !(prediction.median + prediction.half_width).is_finite()
        || !(prediction.half_width - prediction.median).is_finite()
    {
        return Err(invalid(
            "prediction does not match the request or a finite supported benchmark interval",
        ));
    }
    text(&prediction.dataset, 1024)?;
    text(&prediction.reference, 1024)?;
    text(&prediction.rationale, 4096)
}

fn text(value: &str, maximum: usize) -> Result<()> {
    if value.trim().is_empty() || value.len() > maximum {
        return Err(invalid("empty or oversized estimator metadata"));
    }
    Ok(())
}

fn rounded(bytes: u64) -> Result<u64> {
    bytes
        .checked_add((1 << 20) - 1)
        .map(|b| ((b >> 20) << 20).max(1 << 20))
        .filter(|&b| isize::try_from(b).is_ok())
        .ok_or_else(|| invalid("estimator workspace overflow"))
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "error_estimator".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
