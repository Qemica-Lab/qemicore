//! Complete cross-representation allocation records. Additive readers are not
//! validators: numerical consistency requires native replay against trusted
//! controls and sources. No source authentication or physical accuracy is implied.
use serde::{Deserialize, Serialize};

/// Stable final representation tie order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum Representation {
    /// Preparation-aware ordered-prefix search.
    Single,
    /// Preparation-aware spectral-threshold search.
    Double,
    /// Independent-fit rank/width search.
    Thc,
}

/// Costs exist only as part of a feasible outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "JointAllocationOutcome"))]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Outcome {
    /// Feasible allowance and representable matching native cost.
    Feasible {
        /// Logical cost of this exact candidate.
        counts: super::allocation::SfAllocationCounts,
    },
    /// No positive phase allowance remains.
    AllowanceExhausted,
    /// Positive phase allowance, unrepresentable native integer cost.
    CostUnavailable,
    /// DF cost model does not support an empty retained factor set.
    NoRetainedFactors,
}

/// Inclusive finite-width windows, always preparation-aware.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Windows {
    /// Shared root/conditional coefficient widths.
    pub coefficient: [u32; 2],
    /// Root preparation angle widths.
    pub root: [u32; 2],
    /// Conditional preparation angle widths.
    pub conditional: [u32; 2],
}

/// Complete SF prefix/coefficient/preparation candidate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SingleCandidate {
    /// Actual retained prefix length.
    pub rank: usize,
    /// Coefficient, root and conditional widths, in that order.
    pub bits: [u32; 3],
    /// Ideal candidate normalization, Hartree.
    pub lambda: f64,
    /// Omitted source-factor suffix bound, Hartree.
    pub discarded_bound: f64,
    /// Fixed-T-prime replacement bound, Hartree.
    pub one_body_bound: f64,
    /// Finite-coefficient-only bound, Hartree.
    pub coefficient_bound: f64,
    /// Flagged preparation-only bound, Hartree.
    pub preparation_bound: f64,
    /// Inherited and all computed non-QPE terms, Hartree.
    pub non_qpe_bound: f64,
    /// Positive remaining QPE allowance, Hartree; absent when exhausted.
    pub qpe_precision: Option<f64>,
    /// Matching native cost or explicit failure.
    pub outcome: Outcome,
}

/// Complete native SF family.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SingleInfo {
    /// Versioned family algorithm.
    pub method: String,
    /// Inclusive caller-ordered prefix interval.
    pub rank_window: [usize; 2],
    /// Inclusive width intervals.
    pub windows: Windows,
    /// Rank/coefficient/root/conditional-major candidates.
    pub candidates: Vec<SingleCandidate>,
    /// Family minimum; absent means no feasible representable cost.
    pub selected: Option<usize>,
}

/// Complete DF threshold/coefficient/orbital/preparation candidate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DoubleCandidate {
    /// Index in the explicit threshold list.
    pub threshold_index: usize,
    /// Actual C41 threshold, Hartree; not itself an error bound.
    pub threshold: f64,
    /// Retained nonempty factors.
    pub rank: usize,
    /// Total retained eigenvectors.
    pub eigenvectors: usize,
    /// Coefficient, orbital, root and conditional widths, in that order.
    pub bits: [u32; 4],
    /// Ideal normalization; absent for unsupported empty factors.
    pub lambda: Option<f64>,
    /// Actual factor replacement bound at fixed h, Hartree.
    pub replacement_bound: f64,
    /// Fixed-T-prime replacement bound, Hartree.
    pub one_body_bound: f64,
    /// Coefficient-only bound; absent means unavailable, not zero.
    pub coefficient_bound: Option<f64>,
    /// Orbital-only bound; absent means unavailable, not zero.
    pub rotation_bound: Option<f64>,
    /// Preparation-only bound; absent means unavailable, not zero.
    pub preparation_bound: Option<f64>,
    /// Inherited and computed non-QPE terms; absent for unsupported rows.
    pub non_qpe_bound: Option<f64>,
    /// Remaining positive phase allowance; absent when unavailable.
    pub qpe_precision: Option<f64>,
    /// Matching native cost or explicit failure.
    pub outcome: Outcome,
}

/// Complete native DF family.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DoubleInfo {
    /// Versioned family algorithm.
    pub method: String,
    /// Original explicit ordered C41 thresholds, Hartree.
    pub thresholds: Vec<f64>,
    /// Inclusive coefficient/root/conditional windows.
    pub windows: Windows,
    /// Inclusive orbital-angle interval.
    pub rotation_bits: [u32; 2],
    /// Threshold/coefficient/orbital/root/conditional-major candidates.
    pub candidates: Vec<DoubleCandidate>,
    /// Family minimum; absent means no feasible representable cost.
    pub selected: Option<usize>,
}

/// Complete common-reference joint decision, not a serialized Hamiltonian.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "JointAllocationInfo"))]
pub struct Info {
    /// Versioned cross-family search and final tie rule.
    pub method: String,
    /// Actual spatial source dimension.
    pub orbitals: usize,
    /// Original source factor count, before any family truncation/fitting.
    pub reference_rank: usize,
    /// Shared positive algorithmic allowance, Hartree.
    pub target: f64,
    /// Shared inherited bound, excluding each family's computed replacement.
    pub fixed_bound: f64,
    /// Complete enabled SF history; None means disabled, not exhausted.
    pub single: Option<SingleInfo>,
    /// Complete enabled DF history; None means disabled, not exhausted.
    pub double: Option<DoubleInfo>,
    /// Complete enabled independent-fit THC family.
    pub thc: Option<super::thc_allocation::FamilyInfo>,
    /// Cross-family minimum; absent if every enabled family is unsuccessful.
    pub selected: Option<Representation>,
}

/// Workflow family minimum, referencing the corresponding complete history.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FamilyDecision {
    /// The requested family has no representation on this automatic candidate.
    /// No search/history or cost is fabricated in this case.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unavailable: bool,
    /// Native family represented by this decision.
    pub representation: Representation,
    /// SF/DF candidate index, or THC width index within its rank/fixed history.
    pub candidate: Option<usize>,
    /// THC independent-fit rank-history index; absent for fixed THC and SF/DF.
    pub rank_index: Option<usize>,
    /// Actual family-minimum logical counts; absent means no feasible cost.
    pub counts: Option<super::allocation::SfAllocationCounts>,
}

/// Cross-family workflow decision. Complete histories stay in the existing
/// SF row's allocation, resource DF allocation and THC row's allocation fields.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "JointAllocationDecision"))]
pub struct Decision {
    /// Versioned joint workflow policy.
    pub method: String,
    /// Shared algorithmic allowance in Hartree, not full physical accuracy.
    pub target: f64,
    /// Ordered enabled-family minima, including exhausted families.
    pub families: Vec<FamilyDecision>,
    /// Global cost minimum; absent when all declared families are unsuccessful.
    pub selected: Option<Representation>,
    /// Explicit scope, history locations and exclusions.
    pub convention: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn complete_record_round_trips_and_additive_readers_preserve_absence() {
        let value = json!({
            "method":"native-cross-representation-allocation/1", "orbitals":2,
            "reference_rank":3, "target":1.0, "fixed_bound":-0.0,
            "selected":null, "single":null, "thc":null,
            "double": {"method":"native-df-uniform-allocation/1", "thresholds":[0.0,10.0],
                "windows":{"coefficient":[6,7],"root":[6,7],"conditional":[6,7]},
                "rotation_bits":[6,7], "selected":null, "candidates":[{
                    "threshold_index":1,"threshold":10.0,"rank":0,"eigenvectors":0,
                    "bits":[6,6,6,6],"lambda":null,"replacement_bound":0.2,
                    "one_body_bound":0.1,"coefficient_bound":null,"rotation_bound":null,
                    "preparation_bound":null,"non_qpe_bound":null,"qpe_precision":null,
                    "outcome":{"status":"no_retained_factors"},"future_candidate":true
                }]}, "future_result":"accepted"
        });
        let r: Info = serde_json::from_value(value).unwrap();
        assert_eq!(r.fixed_bound.to_bits(), (-0.0_f64).to_bits());
        let text = serde_json::to_string(&r).unwrap();
        let round: Info = serde_json::from_str(&text).unwrap();
        assert_eq!(round, r);
        assert_eq!(round.fixed_bound.to_bits(), r.fixed_bound.to_bits());
        let text = toml::to_string(&r).unwrap();
        let round: Info = toml::from_str(&text).unwrap();
        assert_eq!(round, r);
        let c = round.double.unwrap().candidates[0];
        assert_eq!(c.outcome, Outcome::NoRetainedFactors);
        assert!(c.lambda.is_none() && c.non_qpe_bound.is_none());
    }

    #[test]
    fn feasible_outcomes_require_complete_counts_and_known_status() {
        for value in [
            json!({"status":"feasible"}),
            json!({"status":"unknown"}),
            json!({"status":"feasible", "counts":{"toffolis":10}}),
        ] {
            assert!(serde_json::from_value::<Outcome>(value).is_err());
        }
        let c = super::super::allocation::SfAllocationCounts {
            toffolis_per_step: 10,
            steps: 2,
            toffolis: 20,
            logical_qubits: 8,
            preparation_rotation_bits: 6,
        };
        for o in [
            Outcome::Feasible { counts: c },
            Outcome::NoRetainedFactors,
            Outcome::AllowanceExhausted,
            Outcome::CostUnavailable,
        ] {
            assert_eq!(
                serde_json::from_str::<Outcome>(&serde_json::to_string(&o).unwrap()).unwrap(),
                o
            );
        }
    }
}
