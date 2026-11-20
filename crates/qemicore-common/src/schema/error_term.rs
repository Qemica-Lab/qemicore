//! The typed error term every approximation emits.
//!
//! Changing this later is a rewrite: the shape propagates into every
//! method's return type, so a single-scalar `±f64` shipped now would have to be
//! widened later — invalidating every stored result.
//!
//! Two design choices are deliberate and worth not undoing:
//!
//! **Asymmetric intervals from the start.** Basis-set incompleteness error is
//! one-signed in practice; forcing it into a symmetric `±` throws away
//! information the accuracy contract could otherwise use.
//!
//! **Composition is an explicit, recorded policy — not a hard-coded rule.**
//! Adding in quadrature assumes independence, which is *false* for basis and
//! method error; they are correlated and quadrature will under-report. Linear
//! addition is defensible but over-conservative. Reaction-level estimation
//! needs explicit cancellation between species, which neither
//! expresses. So [`Combination`] is stored in provenance and can change without
//! invalidating the type.

use serde::{Deserialize, Serialize};

/// How much to trust a term. Terms of different bases must never be silently
/// merged: an interval built from one rigorous bound and five heuristics is not
/// a bound, and reporting it as one is the failure mode the error budget exists to prevent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ConfidenceBasis {
    /// Rigorous mathematical bound (e.g. a truncation whose residual is
    /// computable exactly, like density-fitting rank error).
    Bound,
    /// Calibrated against benchmark data with stated coverage.
    Calibrated,
    /// Physically motivated but uncalibrated.
    Heuristic,
}

impl ConfidenceBasis {
    /// Short tag used in the compact report (`bnd` / `est` / `heur`).
    #[must_use]
    pub fn tag(self) -> &'static str {
        match self {
            Self::Bound => "bnd",
            Self::Calibrated => "est",
            Self::Heuristic => "heur",
        }
    }

    /// The weakest of two bases. Composition inherits the weakest input, so a
    /// budget is never advertised as stronger than its softest term.
    #[must_use]
    pub fn weakest(self, other: Self) -> Self {
        match (self, other) {
            (Self::Heuristic, _) | (_, Self::Heuristic) => Self::Heuristic,
            (Self::Calibrated, _) | (_, Self::Calibrated) => Self::Calibrated,
            _ => Self::Bound,
        }
    }
}

/// Which approximation a term accounts for. Each is owned by the crate that
/// makes the approximation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum TermKind {
    /// Finite basis set; residual after CBS extrapolation.
    Basis,
    /// Level of theory relative to the exact solution in that basis.
    Method,
    /// Active-space truncation. Usually dominant in FTQC estimates.
    ActiveSpace,
    /// Embedding or fragmentation boundary.
    Embedding,
    /// Hamiltonian factorization rank truncation. Exactly computable.
    Factorization,
    /// Quantum phase estimation precision — the user-facing knob.
    QpePrecision,
    /// Logical error from the QEC scheme.
    LogicalError,
    /// Finite-grid, threshold, and convergence residue.
    Numeric,
    /// Plane-wave completeness at a kinetic cutoff: the measured difference
    /// between two rungs of a cutoff ladder.
    PlaneWaveCutoff,
    /// Brillouin-zone sampling: the measured difference between two rungs of
    /// a k-mesh ladder.
    KPoint,
    /// Frozen core and pseudisation against an all-electron calculation
    ///.
    Pseudopotential,
    /// Finite-size and image interactions of a supercell (`ε_supercell`).
    Supercell,
    /// Wannier subspace truncation and the screening model of a downfolded
    /// Hamiltonian.
    Downfolding,
}

/// Applicability of benchmark statistics to the current request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum CalibrationStatus {
    /// Statistics of a benchmark only; no job has been assessed.
    BenchmarkOnly,
    /// No known envelope violation, but transfer to this job is not validated.
    Unverified,
    /// At least one measured-domain restriction is violated.
    OutOfDomain,
}

/// Benchmark provenance retained even when its coverage cannot transfer to a job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CalibrationInfo {
    /// Replayed explicit split artifact and descriptive validation evidence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_artifact: Option<SplitArtifactInfo>,
    /// Estimator call identity and unit conversion; absent in older documents.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimator: Option<EstimatorRecord>,
    /// Embedded data file, when identified by the workflow.
    pub dataset: Option<String>,
    /// Method/basis key of the fitted model.
    pub model: String,
    /// Reference against which residuals were measured.
    pub reference: String,
    /// Observable fitted, not necessarily the current job's observable.
    pub quantity: String,
    /// Number of residuals in the fit.
    pub sample_count: usize,
    /// Benchmark's nominal coverage, NOT coverage certified for this job.
    pub nominal_coverage: f64,
    /// Assessment outcome; passing envelope checks is not validation.
    pub status: CalibrationStatus,
    /// Deterministic reasons for the outcome, including missing diagnostics.
    pub reasons: Vec<String>,
}

/// Replayed artifact identity and descriptive held-out validation counts.
/// These counts do not establish predictive coverage for a job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SplitArtifactInfo {
    /// Complete normalized source/partition/group identity.
    pub source_plan_hash: String,
    /// Observations used only to fit the bias.
    pub training_count: usize,
    /// Observations used only to size the interval.
    pub calibration_count: usize,
    /// Untouched validation observations, including uncovered observations.
    pub validation_count: usize,
    /// Covered validation observations; descriptive, never job coverage.
    pub covered_count: usize,
}

/// Provenance captured by the error-estimator dispatch boundary, not the provider.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EstimatorRecord {
    /// Versioned implementation name.
    pub implementation: String,
    /// Content identity of the model, its declared domain and source data.
    pub model_hash: String,
    /// Canonical method/basis/quantity/class/unit/coverage request identity.
    pub request_hash: String,
    /// Explicit calibration class, not an inferred molecular classification.
    pub system_class: String,
    /// Units of the model residuals before conversion to an energy term.
    pub residual_units: String,
    /// Coverage requested of the benchmark statistic, not certified job coverage.
    pub requested_coverage: f64,
    /// Explicit Hartree scale for dimensionless residuals; absent for Hartree data.
    pub scale_hartree: Option<f64>,
}

/// One error term: a signed interval about a computed value, with provenance
/// for how much it should be trusted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ErrorTerm {
    /// Which approximation this accounts for.
    pub kind: TermKind,
    /// Lower deviation, in atomic units, as a non-negative magnitude.
    pub minus: f64,
    /// Upper deviation, in atomic units, as a non-negative magnitude.
    pub plus: f64,
    /// How much to trust it.
    pub basis: ConfidenceBasis,
    /// Coverage probability for a calibrated term, e.g. `0.90`.
    pub coverage: Option<f64>,
    /// Free-text origin, e.g. `GMTKN55 conformal, subset MB16-43`.
    pub source: Option<String>,
    /// Applicability/provenance of benchmark statistics. Absent in older files.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration: Option<CalibrationInfo>,
}

impl ErrorTerm {
    /// A symmetric term.
    #[must_use]
    pub fn symmetric(kind: TermKind, magnitude: f64, basis: ConfidenceBasis) -> Self {
        Self {
            kind,
            minus: magnitude.abs(),
            plus: magnitude.abs(),
            basis,
            coverage: None,
            source: None,
            calibration: None,
        }
    }

    /// An asymmetric term.
    #[must_use]
    pub fn asymmetric(kind: TermKind, minus: f64, plus: f64, basis: ConfidenceBasis) -> Self {
        Self {
            kind,
            minus: minus.abs(),
            plus: plus.abs(),
            basis,
            coverage: None,
            source: None,
            calibration: None,
        }
    }

    /// Largest single-sided deviation.
    #[must_use]
    pub fn magnitude(&self) -> f64 {
        self.minus.max(self.plus)
    }

    /// Restrict a benchmark-derived term to an unvalidated job-level heuristic.
    /// Its numerical width is retained for planning, but not its coverage claim.
    pub fn restrict_calibration(&mut self, status: CalibrationStatus, reasons: Vec<String>) {
        self.basis = ConfidenceBasis::Heuristic;
        self.coverage = None;
        if let Some(info) = self.calibration.as_mut() {
            info.status = status;
            info.reasons = reasons;
        }
    }
}

/// How terms combine into a total.
///
/// Recorded in provenance so the reported interval is always traceable to the
/// rule that produced it, and so the default can tighten as calibration
/// data accumulates without the type changing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum Combination {
    /// Sum of magnitudes. Conservative, assumes worst-case correlation.
    /// The default: reporting tight intervals and later widening them is a
    /// credibility problem, and the reverse is not.
    #[default]
    Linear,
    /// Root-sum-square. Assumes independence — valid only for terms that are
    /// genuinely uncorrelated (e.g. numeric vs. factorization).
    Quadrature,
    /// Largest single term. Useful for diagnosis, not for reporting.
    WorstCase,
}

/// The composed error budget for one result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Budget {
    /// Known missing contributions. A partial budget has no numerical total.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub omitted: Vec<String>,
    /// Contributing terms, in declaration order.
    pub terms: Vec<ErrorTerm>,
    /// Rule used to combine them.
    pub combination: Combination,
}

impl Budget {
    /// An empty budget under the default (conservative) combination rule.
    #[must_use]
    pub fn new() -> Self {
        Self {
            omitted: Vec::new(),
            terms: Vec::new(),
            combination: Combination::default(),
        }
    }

    /// Add a term.
    pub fn push(&mut self, term: ErrorTerm) {
        self.terms.push(term);
    }

    /// Total interval as `(minus, plus)` in atomic units.
    /// Returns `(NaN, NaN)` when `omitted` names any unestimated contribution;
    /// finite known terms must not certify an incomplete overall budget.
    #[must_use]
    pub fn total(&self) -> (f64, f64) {
        if !self.omitted.is_empty() {
            return (f64::NAN, f64::NAN);
        }
        match self.combination {
            Combination::Linear => (
                self.terms.iter().map(|t| t.minus).sum(),
                self.terms.iter().map(|t| t.plus).sum(),
            ),
            Combination::Quadrature => (
                self.terms
                    .iter()
                    .map(|t| t.minus * t.minus)
                    .sum::<f64>()
                    .sqrt(),
                self.terms
                    .iter()
                    .map(|t| t.plus * t.plus)
                    .sum::<f64>()
                    .sqrt(),
            ),
            Combination::WorstCase => (
                self.terms.iter().map(|t| t.minus).fold(0.0, f64::max),
                self.terms.iter().map(|t| t.plus).fold(0.0, f64::max),
            ),
        }
    }

    /// Weakest confidence basis among the terms — what the total may claim.
    /// An explicitly incomplete budget has no overall confidence basis.
    #[must_use]
    pub fn basis(&self) -> Option<ConfidenceBasis> {
        if !self.omitted.is_empty() {
            return None;
        }
        self.terms
            .iter()
            .map(|t| t.basis)
            .reduce(ConfidenceBasis::weakest)
    }

    /// The largest term. Drives the `**dominant**` marker in the report
    /// — the flag that tells a user more QPE precision is wasted
    /// spend until the active space improves.
    #[must_use]
    pub fn dominant(&self) -> Option<&ErrorTerm> {
        if !self.omitted.is_empty() {
            return None;
        }
        self.terms
            .iter()
            .max_by(|a, b| a.magnitude().total_cmp(&b.magnitude()))
    }
}

impl Default for Budget {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restricting_a_legacy_term_clears_coverage_without_changing_its_width() {
        let mut term =
            ErrorTerm::asymmetric(TermKind::Method, 0.02, 0.01, ConfidenceBasis::Calibrated);
        term.coverage = Some(0.9);
        term.restrict_calibration(
            CalibrationStatus::Unverified,
            vec!["legacy metadata absent".into()],
        );
        assert_eq!(term.basis, ConfidenceBasis::Heuristic);
        assert_eq!(term.coverage, None);
        assert_eq!(
            (term.minus.to_bits(), term.plus.to_bits()),
            (0.02_f64.to_bits(), 0.01_f64.to_bits())
        );
        assert!(term.calibration.is_none());
    }

    fn budget() -> Budget {
        let mut b = Budget::new();
        b.push(ErrorTerm::symmetric(
            TermKind::ActiveSpace,
            2.1,
            ConfidenceBasis::Calibrated,
        ));
        b.push(ErrorTerm::symmetric(
            TermKind::Basis,
            1.1,
            ConfidenceBasis::Calibrated,
        ));
        b.push(ErrorTerm::symmetric(
            TermKind::Factorization,
            0.04,
            ConfidenceBasis::Bound,
        ));
        b
    }

    #[test]
    fn linear_is_the_conservative_default() {
        let b = budget();
        assert_eq!(b.combination, Combination::Linear);
        let (minus, plus) = b.total();
        assert!((minus - 3.24).abs() < 1e-12);
        assert!((plus - 3.24).abs() < 1e-12);
    }

    #[test]
    fn quadrature_reports_a_smaller_interval_than_linear() {
        let mut b = budget();
        let (linear, _) = b.total();
        b.combination = Combination::Quadrature;
        let (quad, _) = b.total();
        assert!(
            quad < linear,
            "quadrature must be tighter; that is why it is not the default"
        );
    }

    #[test]
    fn total_inherits_the_weakest_basis() {
        let mut b = budget();
        b.push(ErrorTerm::symmetric(
            TermKind::Method,
            0.5,
            ConfidenceBasis::Heuristic,
        ));
        assert_eq!(b.basis(), Some(ConfidenceBasis::Heuristic));
    }

    #[test]
    fn dominant_term_is_identified() {
        assert_eq!(
            budget().dominant().expect("non-empty").kind,
            TermKind::ActiveSpace
        );
    }
}
