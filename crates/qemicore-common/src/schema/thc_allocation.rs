//! Explicit THC allocation controls and complete native search records.
//! Readers accept additive fields. Numerical consistency requires native
//! replay against separately supplied controls and target-frame sources;
//! deserialization and hashes alone are not validation or authentication.
use serde::{Deserialize, Serialize};

pub mod enclosed;

/// Explicit THC algorithmic allocation request, not a physical-accuracy target.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "ThcAllocationSpec"))]
#[serde(deny_unknown_fields)]
pub struct Spec {
    /// Positive allowance in Hartree for bounded inherited factorization,
    /// actual fitting, finite coefficients/orbitals/preparation and QPE.
    pub algorithm_target_ha: crate::units::Energy,
    /// Inclusive coefficient comparator window, 1..=64.
    pub coefficient_bits: [u32; 2],
    /// Inclusive orbital angle window, 3..=64.
    pub rotation_bits: [u32; 2],
    /// Inclusive flagged preparation window, 3..=64.
    pub preparation_bits: [u32; 2],
    /// Optional independent-fit rank window. Ordinary THC rows only; absent
    /// searches widths at the actual existing fit, including retained providers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank_window: Option<[usize; 2]>,
}

/// Complete allocation decision belonging to one actual THC row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "ThcAllocationReport"))]
#[serde(tag = "scope", rename_all = "snake_case")]
pub enum Report {
    /// Same fit, rank, normalization and scalar restoration at every width.
    Fixed {
        /// Complete native fixed-fit search history.
        history: Info,
    },
    /// Every rank fitted independently; the selected row uses its actual fit.
    Family {
        /// Complete native rank/width search history.
        history: FamilyInfo,
    },
    /// Original-source outward enclosures, not separate point error estimates.
    Enclosed {
        /// Complete fixed-fit or independently fitted rank/width history.
        history: enclosed::Info,
    },
}

impl Report {
    /// The selected legacy point candidate and rank-specific scalars.
    /// Enclosed reports use [`Self::enclosed_selected`] instead.
    /// None means no feasible candidate, not an implicit reference selection.
    pub fn selected(&self) -> Option<(&Info, &Candidate)> {
        match self {
            Self::Fixed { history } => history
                .selected
                .and_then(|i| history.candidates.get(i))
                .map(|c| (history, c)),
            Self::Family { history } => history.selected.and_then(|(r, c)| {
                let info = &history.ranks.get(r)?.allocation;
                Some((info, info.candidates.get(c)?))
            }),
            Self::Enclosed { .. } => None,
        }
    }

    /// Selected original-source enclosure and its actual rank/restoration.
    pub fn enclosed_selected(&self) -> Option<(&enclosed::Rank, &enclosed::Candidate)> {
        let Self::Enclosed { history } = self else {
            return None;
        };
        let (r, c) = history.selected?;
        let rank = history.ranks.get(r)?;
        Some((rank, rank.candidates.get(c)?))
    }

    /// Actual selected QPE allowance for either allocation convention.
    pub fn selected_qpe(&self) -> Option<f64> {
        self.selected()
            .and_then(|(_, c)| c.qpe_precision)
            .or_else(|| self.enclosed_selected().and_then(|(_, c)| c.qpe_precision))
    }
}

/// Explicit total/fixed allowances (Hartree) and inclusive width windows.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "ThcAllocationSettings"))]
pub struct Settings {
    /// Total modeled allowance, not complete chemical accuracy.
    pub target: f64,
    /// Inherited bound in the actual target frame.
    pub fixed_bound: f64,
    /// Coefficient comparator window, 1..=64.
    pub coefficient_bits: [u32; 2],
    /// Orbital angle window, 3..=64.
    pub rotation_bits: [u32; 2],
    /// Padded preparation angle window, 3..=64.
    pub preparation_bits: [u32; 2],
}

/// Feasible counts cannot be detached from their outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "ThcAllocationOutcome"))]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Outcome {
    /// The remaining positive QPE allowance has a representable native cost.
    Feasible {
        /// Toffolis per walk step.
        toffolis_per_step: u64,
        /// QPE walk steps.
        steps: u64,
        /// Total Toffolis.
        toffolis: u64,
        /// Logical qubits, including ancillas and phase control.
        logical_qubits: u64,
        /// Actual explicit preparation width in this cost.
        preparation_rotation_bits: u32,
    },
    /// No positive QPE allowance remains.
    AllowanceExhausted,
    /// Positive QPE allowance, but native integer cost is unrepresentable.
    CostUnavailable,
}

/// One ordered width triple, including unsuccessful candidates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "ThcAllocationCandidate"))]
pub struct Candidate {
    /// Coefficient, orbital and preparation widths, in that order.
    pub bits: [u32; 3],
    /// Coefficient-only operator bound, Hartree.
    pub coefficient_bound: f64,
    /// Orbital-only operator bound, Hartree.
    pub rotation_bound: f64,
    /// Flag-preserving preparation-only bound, Hartree.
    pub preparation_bound: f64,
    /// Actual failure probability, without postselection.
    pub failure_probability: f64,
    /// Fixed + ((coefficient + orbital) + preparation), Hartree.
    pub non_qpe_bound: f64,
    /// Positive remaining QPE allowance, Hartree; absent when exhausted.
    pub qpe_precision: Option<f64>,
    /// Actual coupled logical cost, or explicit unsuccessful outcome.
    pub outcome: Outcome,
}

/// Complete fixed-fit history. This is not a serialized factorization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "ThcAllocationInfo"))]
pub struct Info {
    /// Versioned native search and comparison rule.
    pub method: String,
    /// Fully explicit controls, with no inferred defaults.
    pub settings: Settings,
    /// Spatial dimension in the actual target frame.
    pub orbitals: usize,
    /// Retained leaf count, including zero leaves.
    pub rank: usize,
    /// Width of each padded index register.
    pub register_bits: u32,
    /// Number of valid triangular/sentinel labels.
    pub entries: usize,
    /// Ideal normalization, Hartree, fixed across this width family.
    pub lambda: f64,
    /// Fixed electronic scalar restoration, Hartree; excludes nuclear/core.
    pub electronic_offset: f64,
    /// Corrected one-body trace, Hartree.
    pub one_body_trace: f64,
    /// Original factor centering, Hartree, without failure-identity absorption.
    pub factor_centering: f64,
    /// Coefficient-major, orbital-major, preparation-major complete history.
    pub candidates: Vec<Candidate>,
    /// Global lexicographic cost winner; absent means none is feasible.
    pub selected: Option<usize>,
}

/// Same explicitly declared local-fit settings at every searched rank.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FitSettings {
    /// Native objective: factors or integrals.
    pub objective: String,
    /// Maximum accepted nonlinear steps.
    pub max_iterations: usize,
    /// Relative objective residual target, not a Hartree bound.
    pub residual_target: f64,
    /// Projected-gradient stopping tolerance.
    pub gradient_tolerance: f64,
    /// Product-metric eigenvalue-ratio cutoff.
    pub metric_cutoff: f64,
}

/// One independent fit and its complete width family.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "ThcAllocationRank"))]
pub struct Rank {
    /// Local stop: residual_target, stationary, iteration_limit, line_search_stalled.
    pub stop: String,
    /// Actual accepted nonlinear steps, excluding the initial linear fit.
    pub accepted_steps: usize,
    /// Relative residual for the declared objective.
    pub relative_residual: f64,
    /// Factor residual, also when the objective is integrals.
    pub factor_relative_residual: f64,
    /// Actual fit replacement bound at fixed normal-ordered h, Hartree.
    pub replacement_bound: f64,
    /// Its fixed bound is inherited + replacement exactly once.
    pub allocation: Info,
}

/// Complete independent-fit rank family, not a source-identity certificate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FamilyInfo {
    /// Versioned exhaustive rank search and tie-breaking rule.
    pub method: String,
    /// Original width controls; fixed bound excludes per-rank replacement.
    pub settings: Settings,
    /// Inclusive explicit rank window.
    pub rank_window: [usize; 2],
    /// Same fitting controls for every independently initialized rank.
    pub fit: FitSettings,
    /// Rank-major histories, including unsuccessful candidates.
    pub ranks: Vec<Rank>,
    /// (Rank-history index, width-history index), absent when none is feasible.
    pub selected: Option<(usize, usize)>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(outcome: Outcome) -> Info {
        Info {
            method: "native-thc-retained-width-allocation/1".into(),
            settings: Settings {
                target: 0.02,
                fixed_bound: -0.0,
                coefficient_bits: [64, 64],
                rotation_bits: [64, 64],
                preparation_bits: [64, 64],
            },
            orbitals: 2,
            rank: 2,
            register_bits: 2,
            entries: 5,
            lambda: 1.2,
            electronic_offset: -0.7,
            one_body_trace: -0.6,
            factor_centering: -0.1,
            candidates: vec![Candidate {
                bits: [64, 64, 64],
                coefficient_bound: 1e-18,
                rotation_bound: -0.0,
                preparation_bound: 2e-18,
                failure_probability: 1e-18 / 1.2,
                non_qpe_bound: 3e-18,
                qpe_precision: (outcome != Outcome::AllowanceExhausted)
                    .then_some(0.019_999_999_999_999_997),
                outcome,
            }],
            selected: matches!(outcome, Outcome::Feasible { .. }).then_some(0),
        }
    }

    #[test]
    fn thc_allocation_outcomes_roundtrip_without_detached_feasible_counts() {
        for outcome in [
            Outcome::AllowanceExhausted,
            Outcome::CostUnavailable,
            Outcome::Feasible {
                toffolis_per_step: 123,
                steps: 456,
                toffolis: 56088,
                logical_qubits: 89,
                preparation_rotation_bits: 64,
            },
        ] {
            let a = info(outcome);
            let bytes = serde_json::to_vec(&a).unwrap();
            let b: Info = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(a, b);
            assert_eq!(
                a.settings.fixed_bound.to_bits(),
                b.settings.fixed_bound.to_bits()
            );
            let a = &a.candidates[0];
            let b = &b.candidates[0];
            for (a, b) in [
                (a.coefficient_bound, b.coefficient_bound),
                (a.rotation_bound, b.rotation_bound),
                (a.preparation_bound, b.preparation_bound),
                (a.failure_probability, b.failure_probability),
                (a.non_qpe_bound, b.non_qpe_bound),
            ] {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            assert_eq!(
                a.qpe_precision.map(f64::to_bits),
                b.qpe_precision.map(f64::to_bits)
            );
        }
        // A feasible outcome cannot be decoded without its required counts.
        assert!(serde_json::from_str::<Outcome>(r#"{"status":"feasible"}"#).is_err());
    }

    #[test]
    fn thc_allocation_family_roundtrip_accepts_additive_result_fields() {
        let a = FamilyInfo {
            method: "native-thc-rank-width-allocation/1".into(),
            settings: info(Outcome::AllowanceExhausted).settings,
            rank_window: [2, 2],
            fit: FitSettings {
                objective: "integrals".into(),
                max_iterations: 0,
                residual_target: 1e-8,
                gradient_tolerance: 1e-8,
                metric_cutoff: 1e-10,
            },
            ranks: vec![Rank {
                stop: "iteration_limit".into(),
                accepted_steps: 0,
                relative_residual: 0.01,
                factor_relative_residual: 0.02,
                replacement_bound: 0.03,
                allocation: info(Outcome::AllowanceExhausted),
            }],
            selected: None,
        };
        let mut v = serde_json::to_value(&a).unwrap();
        v["future"] = serde_json::json!(true);
        v["ranks"][0]["future"] = serde_json::json!(42);
        v["ranks"][0]["allocation"]["candidates"][0]["future"] =
            serde_json::json!({"note": "extra"});
        let b: FamilyInfo = serde_json::from_slice(&serde_json::to_vec(&v).unwrap()).unwrap();
        assert_eq!(a, b);
        assert_eq!(b.settings.fixed_bound.to_bits(), (-0.0_f64).to_bits());
        assert!(b.selected.is_none());
    }
}
