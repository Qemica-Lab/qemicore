//! A calibration: measured error models, one per level of theory.
//!
//! # What is being calibrated against
//!
//! Every model here is a statement about one level *relative to a reference
//! level*, and which reference is recorded on the model. That is not a detail
//! to skim. The contract's ladder tops out at MP2 in a complete-basis
//! extrapolation. Cheap rungs are measured against that reference; its own
//! reaction-energy errors are measured against the embedded W4-11 benchmark.
//! The separate MP2/full-CI model describes an absolute correlation-energy miss
//! in the same basis. None is experimental coverage for an arbitrary job.
//!
//! The consequence, stated so that nobody has to infer it: a `Calibrated`
//! interval from this file is a benchmark statistic. Its reference, quantity
//! and nominal coverage travel with it as `benchmark_only` metadata. A workflow
//! must assess applicability before transferring it to a new calculation;
//! unverified or out-of-domain transfers clear coverage and become heuristics.
//!
//! # Provenance travels with the numbers
//!
//! A calibration file records the engine version that produced it, the
//! reference level, and every reaction. A calibration produced by one build and
//! consumed by another is exactly the kind of drift the run id exists to
//! prevent, and a test asserts the vendored file's version is the current one.

use std::collections::BTreeMap;

use qemicore_common::schema::error_term::{
    CalibrationInfo, CalibrationStatus, ConfidenceBasis, ErrorTerm, TermKind,
};
use qemicore_common::units::Energy;
use qemicore_common::{QError, Result};
use serde::{Deserialize, Serialize};

use crate::conformal::{Interval, interval};

pub mod classed;
pub mod closed_row;
pub mod row;
pub mod split;

/// Schema version of a calibration file.
pub const SCHEMA: &str = "calibration/0.1";

/// A measured error model for one level of theory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ErrorModel {
    /// Method name, as `method.method` takes it.
    pub method: String,
    /// Basis name, as `method.basis` takes it.
    pub basis: String,
    /// The level the residuals were measured against.
    pub reference: String,
    /// What was compared: `"reaction energy"` for now.
    pub quantity: String,
    /// The residuals themselves, `computed − reference`, in Hartree.
    ///
    /// Kept rather than summarized, so a consumer can rebuild an interval at any
    /// coverage rather than only the one recorded — and so a reader can see
    /// the tail that the interval is protecting against.
    pub residuals: Vec<f64>,
    /// Coverage the recorded interval was built for.
    pub coverage: f64,
    /// Median residual, Hartree: the systematic part.
    pub median: f64,
    /// Half-width about the median, Hartree.
    pub half_width: f64,
}

impl ErrorModel {
    /// Build a model from residuals at a coverage.
    ///
    /// # Errors
    /// As [`interval`]: an impossible coverage, a non-finite residual, or too
    /// few residuals to support the coverage.
    pub fn fit(
        method: &str,
        basis: &str,
        reference: &str,
        quantity: &str,
        residuals: Vec<f64>,
        coverage: f64,
    ) -> Result<Self> {
        let fitted = interval(&residuals, coverage)?;
        Ok(Self {
            method: method.to_string(),
            basis: basis.to_string(),
            reference: reference.to_string(),
            quantity: quantity.to_string(),
            residuals,
            coverage,
            median: fitted.median,
            half_width: fitted.half_width,
        })
    }

    /// The interval this model records.
    #[must_use]
    pub fn interval(&self) -> Interval {
        Interval {
            half_width: self.half_width,
            median: self.median,
            coverage: self.coverage,
            count: self.residuals.len(),
        }
    }

    /// Rebuild the interval at another coverage from the stored residuals.
    ///
    /// # Errors
    /// As [`interval`].
    pub fn at_coverage(&self, coverage: f64) -> Result<Interval> {
        interval(&self.residuals, coverage)
    }

    /// The model as a term for the error budget.
    ///
    /// `Calibrated`, with the coverage set and the source naming the reference
    /// level — because a reader of the budget must be able to see that this
    /// term is relative to MP2 and not to the truth.
    /// This legacy helper assumes Hartree residuals. For explicit unit checks,
    /// dimensionless scaling and recorded dispatch use [`crate::estimator`].
    #[must_use]
    pub fn error_term(&self) -> ErrorTerm {
        let (minus, plus) = self.interval().deviations();
        let mut term =
            ErrorTerm::asymmetric(TermKind::Method, minus, plus, ConfidenceBasis::Calibrated);
        term.coverage = Some(self.coverage);
        term.calibration = Some(CalibrationInfo {
            split_artifact: None,
            estimator: None,
            dataset: None,
            model: Calibration::key(&self.method, &self.basis),
            reference: self.reference.clone(),
            quantity: self.quantity.clone(),
            sample_count: self.residuals.len(),
            nominal_coverage: self.coverage,
            status: CalibrationStatus::BenchmarkOnly,
            reasons: vec!["benchmark statistics only; no job applicability assessed".into()],
        });
        let reference = if self.reference.contains('/') {
            "the best level this engine has, not experiment"
        } else {
            "a published coupled-cluster benchmark, not experiment"
        };
        term.source = Some(format!(
            "empirical median-centered interval over {} residuals of {}, {}/{} against {}; the reference is \
             {reference}",
            self.residuals.len(),
            self.quantity,
            self.method,
            self.basis,
            self.reference
        ));
        term
    }

    /// The interval's half-width in kcal/mol, for a sentence.
    #[must_use]
    pub fn half_width_kcal(&self) -> f64 {
        Energy::hartree(self.half_width).as_kcal_per_mol()
    }
}

/// A set of error models, keyed by level.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Calibration {
    /// Schema version.
    pub schema: String,
    /// Engine version that produced it.
    pub engine: String,
    /// The reference level every model is relative to.
    pub reference: String,
    /// How the reference was chosen, in a sentence a reader needs.
    pub reference_note: String,
    /// Names of the reactions, in the order their residuals appear.
    pub reactions: Vec<String>,
    /// Models by `"METHOD/BASIS"`.
    pub models: BTreeMap<String, ErrorModel>,
}

impl Calibration {
    /// The key a level is stored under.
    #[must_use]
    pub fn key(method: &str, basis: &str) -> String {
        format!("{}/{}", method.to_ascii_uppercase(), basis)
    }

    /// The model for a level, if one was calibrated.
    #[must_use]
    pub fn model(&self, method: &str, basis: &str) -> Option<&ErrorModel> {
        self.models.get(&Self::key(method, basis))
    }

    /// Parse a calibration file.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for malformed JSON or a schema this
    /// build does not read.
    pub fn from_json(text: &str) -> Result<Self> {
        let parsed: Self = serde_json::from_str(text).map_err(|e| QError::InvalidInput {
            field: "calibration".into(),
            message: format!("not a calibration file: {e}"),
        })?;
        if parsed.schema != SCHEMA {
            return Err(QError::InvalidInput {
                field: "calibration.schema".into(),
                message: format!("expected {SCHEMA}, got {}", parsed.schema),
            });
        }
        Ok(parsed)
    }

    /// Render as JSON.
    ///
    /// # Errors
    /// Returns [`QError::Internal`] if serialization fails.
    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string_pretty(self).map_err(|e| QError::Internal {
            location: "qemicore-uq/calibration".into(),
            message: e.to_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> ErrorModel {
        let residuals: Vec<f64> = (0..20).map(|i| 0.001 * f64::from(i) + 0.005).collect();
        ErrorModel::fit(
            "RHF",
            "6-31G",
            "MP2/cc-pV[DT]Z",
            "reaction energy",
            residuals,
            0.90,
        )
        .expect("model")
    }

    /// The term that reaches the budget is calibrated, carries its coverage,
    /// and names the reference — the three things a reader of the budget needs
    /// to not over-trust it.
    #[test]
    fn the_error_term_is_calibrated_and_names_its_reference() {
        let term = model().error_term();
        let info = term.calibration.as_ref().expect("benchmark provenance");
        assert_eq!(info.status, CalibrationStatus::BenchmarkOnly);
        assert_eq!(info.sample_count, 20);
        assert_eq!(info.nominal_coverage.to_bits(), 0.90_f64.to_bits());
        assert_eq!(term.basis, ConfidenceBasis::Calibrated);
        assert_eq!(term.coverage, Some(0.90));
        let source = term.source.expect("a source");
        assert!(source.contains("MP2/cc-pV[DT]Z"), "{source}");
        assert!(source.contains("not experiment"), "{source}");
        // Every residual is positive: the method overshoots, so the truth lies
        // BELOW the computed value and the larger deviation is on the minus
        // side. The first version of this assertion had it the other way round
        // — the same backwards intuition the code itself started with.
        assert!(
            term.minus > term.plus,
            "minus {} plus {}",
            term.minus,
            term.plus
        );
        assert!(
            term.plus.abs() < 1e-12,
            "the whole interval sits below the value"
        );
    }

    /// The file round-trips, and the residuals survive so an interval can be
    /// rebuilt at another coverage.
    #[test]
    fn a_calibration_round_trips_through_json() {
        let mut models = BTreeMap::new();
        let m = model();
        models.insert(Calibration::key(&m.method, &m.basis), m);
        let calibration = Calibration {
            schema: SCHEMA.into(),
            engine: "0.1.0".into(),
            reference: "MP2/cc-pV[DT]Z".into(),
            reference_note: "the top of the ladder".into(),
            reactions: (0..20).map(|i| format!("r{i}")).collect(),
            models,
        };
        let text = calibration.to_json().expect("json");
        let back = Calibration::from_json(&text).expect("parse");
        assert_eq!(back, calibration);

        let looked_up = back.model("rhf", "6-31G").expect("case-insensitive method");
        let tighter = looked_up.at_coverage(0.80).expect("interval");
        assert!(tighter.half_width <= looked_up.half_width);
    }

    /// A file from another schema is refused rather than read with missing
    /// fields defaulted.
    #[test]
    fn a_foreign_schema_is_refused() {
        let text = r#"{"schema":"calibration/9.9","engine":"","reference":"","reference_note":"","reactions":[],"models":{}}"#;
        assert!(Calibration::from_json(text).is_err());
    }

    #[test]
    fn fitting_keeps_extreme_models_serializable_and_refuses_overflow() {
        let fit =
            |residuals| ErrorModel::fit("RHF", "test", "native fixture", "energy", residuals, 0.90);
        for value in [f64::MAX, -f64::MAX] {
            let fitted = fit(vec![value; 20]).unwrap();
            let text = serde_json::to_string(&fitted).unwrap();
            assert!(!text.contains("null"));
            let back: ErrorModel = serde_json::from_str(&text).unwrap();
            assert_eq!(back, fitted);
            assert_eq!(
                back.at_coverage(0.80).unwrap().median.to_bits(),
                value.to_bits()
            );
            let term = back.error_term();
            assert!(term.minus.is_finite() && term.plus.is_finite());
        }
        let mut residuals = vec![f64::MAX; 20];
        residuals[0] = -f64::MAX;
        assert_eq!(fit(residuals).unwrap_err().code(), "INVALID_INPUT");
        let mut residuals = vec![0.75 * f64::MAX; 30];
        residuals[..10].fill(0.0);
        assert_eq!(fit(residuals).unwrap_err().code(), "INVALID_INPUT");
    }
}
