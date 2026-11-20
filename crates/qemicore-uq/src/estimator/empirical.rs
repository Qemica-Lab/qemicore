//! Validated native empirical models borrowed from explicit calibration sources.
use super::{
    Ctx, ErrorEstimator, Identity, Prediction, Request, ResidualUnits, Result, invalid, rounded,
    text,
};
use crate::{Calibration, ErrorModel, Interval, calibration::SCHEMA, interval};
use qemicore_common::hash::content_hash;
use qemicore_tensor::workspace::Reservation;

/// Version of the native recorded empirical estimator.
pub const IMPLEMENTATION: &str = "native-empirical-interval/1";
const MAX_RESIDUALS: usize = 1_048_576;
const MAX_METADATA: usize = 1_048_576;

/// An explicitly declared calibration source; no runtime file or network access.
#[derive(Debug, Clone, Copy)]
pub struct Source<'a> {
    /// Caller-retained parsed calibration, borrowed immutably.
    pub calibration: &'a Calibration,
    /// Dataset identifier recorded with every prediction.
    pub dataset: &'a str,
    /// Expected engine version; mismatched calibrations are refused.
    pub engine: &'a str,
    /// Caller-declared measured population, not inferred molecular membership.
    pub system_class: &'a str,
    /// Units of the source residuals.
    pub units: ResidualUnits,
}

/// Immutable validated native model with a content-hashed source and domain.
#[derive(Debug)]
pub struct EmpiricalEstimator<'a> {
    model: &'a ErrorModel,
    source: Source<'a>,
    identity: Identity,
    fitted: Interval,
}

impl<'a> EmpiricalEstimator<'a> {
    /// Select and validate a model, including its recorded summary against residuals.
    /// Input/model storage remains caller-owned; transient validation/hash storage
    /// is admitted before allocation and released before return.
    /// # Errors
    /// Refuses mismatched engine/schema/keys, inconsistent samples or summaries,
    /// excessive metadata, exhausted memory and cancellation.
    pub fn new(ctx: &Ctx, source: Source<'a>, method: &str, basis: &str) -> Result<Self> {
        ctx.check_cancelled()?;
        text(method, 1024)?;
        text(basis, 1024)?;
        let calibration = source.calibration;
        if calibration.schema != SCHEMA || calibration.engine != source.engine {
            return Err(invalid("calibration schema or engine version mismatch"));
        }
        let model = calibration
            .model(method, basis)
            .ok_or_else(|| invalid("no empirical model for the requested method/basis"))?;
        if !model.method.eq_ignore_ascii_case(method)
            || model.basis != basis
            || model.residuals.len() != calibration.reactions.len()
            || model.residuals.len() > MAX_RESIDUALS
        {
            return Err(invalid(
                "model key, residual count or sample identities are inconsistent",
            ));
        }
        let metadata = metadata_bytes(ctx, source, model)?;
        let bytes = rounded(
            (model.residuals.len() as u64)
                .checked_mul(256)
                .and_then(|b| b.checked_add(metadata.saturating_mul(16)))
                .and_then(|b| b.checked_add(1 << 20))
                .ok_or_else(|| invalid("empirical validation workspace overflow"))?,
        )?;
        let _memory = Reservation::new(ctx, bytes)?;
        let mut identities = std::collections::BTreeSet::new();
        for name in &calibration.reactions {
            ctx.check_cancelled()?;
            if !identities.insert(name) {
                return Err(invalid("duplicate calibration observation identity"));
            }
        }
        let fitted = interval(&model.residuals, model.coverage)?;
        ctx.check_cancelled()?;
        if !fitted.median.is_finite()
            || !fitted.half_width.is_finite()
            || fitted.median.to_bits() != model.median.to_bits()
            || fitted.half_width.to_bits() != model.half_width.to_bits()
        {
            return Err(invalid(
                "recorded empirical interval disagrees with its residual sample",
            ));
        }
        let model_hash = content_hash(
            &(
                IMPLEMENTATION,
                &calibration.schema,
                &calibration.engine,
                &calibration.reference,
                &calibration.reference_note,
                &calibration.reactions,
                source.dataset,
                source.system_class,
                source.units,
                model,
            ),
            "empirical-error-model/1",
        )?
        .to_string();
        ctx.check_cancelled()?;
        Ok(Self {
            model,
            source,
            identity: Identity {
                implementation: IMPLEMENTATION.into(),
                model_hash,
            },
            fitted,
        })
    }

    /// Exact lookup request at the model's recorded coverage.
    #[must_use]
    pub fn request(&self) -> Request {
        Request {
            method: self.model.method.to_ascii_uppercase(),
            basis: self.model.basis.clone(),
            quantity: self.model.quantity.clone(),
            system_class: self.source.system_class.into(),
            units: self.source.units,
            coverage: self.model.coverage,
        }
    }

    fn validate(&self, request: &Request) -> Result<()> {
        super::validate_request(request)?;
        if !request.method.eq_ignore_ascii_case(&self.model.method)
            || request.basis != self.model.basis
            || request.quantity != self.model.quantity
            || request.system_class != self.source.system_class
            || request.units != self.source.units
        {
            return Err(invalid(
                "empirical request does not match the model's method, basis, quantity, class and units",
            ));
        }
        Ok(())
    }
}

impl ErrorEstimator for EmpiricalEstimator<'_> {
    fn identity(&self) -> &Identity {
        &self.identity
    }

    fn workspace_bytes(&self, request: &Request) -> Result<u64> {
        self.validate(request)?;
        // Two sample arrays and stable-sort scratch, plus bounded output metadata.
        rounded(
            (self.model.residuals.len() as u64)
                .checked_mul(32)
                .and_then(|b| b.checked_add(1 << 20))
                .ok_or_else(|| invalid("empirical workspace overflow"))?,
        )
    }

    fn predict(&self, ctx: &Ctx, request: &Request) -> Result<Prediction> {
        ctx.check_cancelled()?;
        let _memory = Reservation::new(ctx, self.workspace_bytes(request)?)?;
        let fitted = if request.coverage.to_bits() == self.fitted.coverage.to_bits() {
            self.fitted
        } else {
            interval(&self.model.residuals, request.coverage)?
        };
        ctx.check_cancelled()?;
        Ok(Prediction {
            request: request.clone(),
            dataset: self.source.dataset.into(),
            reference: self.model.reference.clone(),
            sample_count: fitted.count,
            median: fitted.median,
            half_width: fitted.half_width,
            rationale: format!(
                "Native empirical median-centered interval over {} residuals of {}, {}/{} against {}; class {}. Benchmark statistics only; matching the declared domain does not certify job coverage.",
                fitted.count,
                self.model.quantity,
                self.model.method,
                self.model.basis,
                self.model.reference,
                self.source.system_class
            ),
        })
    }
}

fn metadata_bytes(ctx: &Ctx, source: Source<'_>, model: &ErrorModel) -> Result<u64> {
    let mut total = 0_usize;
    for value in [
        source.dataset,
        source.engine,
        source.system_class,
        &source.calibration.reference,
        &model.method,
        &model.basis,
        &model.quantity,
        &model.reference,
    ] {
        text(value, 1024)?;
        total = total.saturating_add(value.len());
    }
    text(&source.calibration.reference_note, MAX_METADATA)?;
    total = total.saturating_add(source.calibration.reference_note.len());
    for name in &source.calibration.reactions {
        ctx.check_cancelled()?;
        text(name, 1024)?;
        total = total.saturating_add(name.len());
        if total > MAX_METADATA {
            return Err(invalid("empirical metadata exceeds one MiB"));
        }
    }
    if total > MAX_METADATA {
        return Err(invalid("empirical metadata exceeds one MiB"));
    }
    Ok(total as u64)
}
