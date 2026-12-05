//! Embedded default estimator dispatch shared by planning, results and cache guards.
use super::{CALIBRATION, FCI};
#[cfg(test)]
use super::{W4, W4_HYDROGENATION};
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::error_term::{ErrorTerm, TermKind},
    units::Energy,
};
use qemicore_uq::{
    Calibration,
    estimator::{self, EmpiricalEstimator, ResidualUnits, Source},
};

#[derive(Clone, Copy)]
pub(super) enum Dataset {
    Ladder,
    Dft,
    /// The pooled same-sample W4-11 bands. No contract term is one any more
    /// (`classes` replays held-out models from the same residuals), so these
    /// are built only by tests: to hold the vendored files to their recorded
    /// intervals and to construct what an earlier build stored.
    #[cfg(test)]
    Hydrogenation,
    #[cfg(test)]
    Atomization,
    Fci,
}

impl Dataset {
    fn source(self) -> Source<'static> {
        let (calibration, dataset, system_class, units): (&Calibration, _, _, _) = match self {
            Self::Ladder => (
                &CALIBRATION,
                "data/benchmarks/ladder-reactions.json",
                "closed-shell-reaction-benchmark",
                ResidualUnits::Hartree,
            ),
            Self::Dft => (
                &super::dft::CALIBRATION,
                "data/benchmarks/dft-ladder-reactions.json",
                "closed-shell-reaction-benchmark",
                ResidualUnits::Hartree,
            ),
            #[cfg(test)]
            Self::Hydrogenation => (
                &W4_HYDROGENATION,
                "data/benchmarks/w4-11-hydrogenation-calibration.json",
                "w4-11-hydrogenation-benchmark",
                ResidualUnits::Hartree,
            ),
            #[cfg(test)]
            Self::Atomization => (
                &W4,
                "data/benchmarks/w4-11-calibration.json",
                "w4-11-atomization-benchmark",
                ResidualUnits::Hartree,
            ),
            Self::Fci => (
                &FCI,
                "data/benchmarks/fci-mp2-calibration.json",
                "fci-single-reference-benchmark",
                ResidualUnits::Dimensionless,
            ),
        };
        Source {
            calibration,
            dataset,
            engine: env!("CARGO_PKG_VERSION"),
            system_class,
            units,
        }
    }
}

pub(super) fn term(
    ctx: &Ctx,
    dataset: Dataset,
    method: &str,
    basis: &str,
    scale: Option<Energy>,
) -> Result<Option<ErrorTerm>> {
    ctx.check_cancelled()?;
    let source = dataset.source();
    if source.calibration.model(method, basis).is_none() {
        return Ok(None);
    }
    let model = EmpiricalEstimator::new(ctx, source, method, basis)?;
    let record = estimator::estimate(ctx, &model, &model.request())?;
    let mut term = record.energy_term(TermKind::Method, scale)?;
    if let Some(source) = term.source.as_mut() {
        source.push_str(" The embedded reference is computed theory, not experiment.");
    }
    Ok(Some(term))
}

pub(super) fn current(ctx: &Ctx, term: &ErrorTerm, correlation: Option<f64>) -> bool {
    let Some(info) = &term.calibration else {
        return true;
    };
    // A term with a split-artifact record is one of the reference rung's
    // held-out class models, replayed by `classes` and not by the empirical
    // estimator below; an explicit `task.split_calibration` term is held to
    // its own artifact before it reaches here.
    if info.split_artifact.is_some() {
        return super::classes::is_current(term) || super::rows::is_current(term);
    }
    let Some(record) = &info.estimator else {
        return false;
    };
    let Some((method, basis)) = info.model.split_once('/') else {
        return false;
    };
    let dataset = match info.dataset.as_deref() {
        Some("data/benchmarks/ladder-reactions.json") => Dataset::Ladder,
        Some("data/benchmarks/dft-ladder-reactions.json") => Dataset::Dft,
        Some("data/benchmarks/fci-mp2-calibration.json") => Dataset::Fci,
        // A W4-11 term reaches here only without a split-artifact record:
        // the pooled same-sample band a build before the class models
        // stored. This build writes no such term, so it is stale whatever
        // its width, and is recomputed under the same job identity.
        _ => return false,
    };
    let scale = if matches!(dataset, Dataset::Fci) {
        let Some(correlation) = correlation else {
            return false;
        };
        Some(Energy::hartree(correlation.abs()))
    } else {
        None
    };
    let Ok(Some(expected)) = self::term(ctx, dataset, method, basis, scale) else {
        return false;
    };
    let Some(expected_info) = expected.calibration else {
        return false;
    };
    term.kind == expected.kind
        && expected_info.split_artifact == info.split_artifact
        && expected_info.estimator.as_ref() == Some(record)
        && expected_info.reference == info.reference
        && expected_info.quantity == info.quantity
        && expected_info.sample_count == info.sample_count
        && expected_info.nominal_coverage.to_bits() == info.nominal_coverage.to_bits()
        && expected.minus.to_bits() == term.minus.to_bits()
        && expected.plus.to_bits() == term.plus.to_bits()
}

#[cfg(test)]
mod tests;
