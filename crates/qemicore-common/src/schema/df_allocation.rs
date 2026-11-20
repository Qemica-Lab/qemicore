//! Typed records for joint DF threshold, coefficient-width and QPE allocation.
//!
//! Histories belong to the resource result, not only its DF row: a failed search must remain
//! reportable even when the reference threshold retains no factors.

use serde::{Deserialize, Serialize};

use crate::units::Energy;

pub mod enclosed;

/// Declared DF-only algorithmic search family, not complete chemical accuracy.
/// Numeric validation and default materialization belong to the job resolver.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DfAllocationSpec {
    /// Positive total allowance for inherited bounded factorization, actual
    /// second-factorization replacement, fixed-T-prime shift, coefficients and
    /// QPE, in Hartree. Rotation error is included only with a rotation window;
    /// physical and synthesis errors remain excluded.
    pub algorithm_target_ha: Energy,
    /// Explicit nonempty strictly increasing nonnegative C41 thresholds.
    /// Products of factor spectral weights have Hartree units; a threshold is
    /// not itself a replacement-error bound. Order is preserved, not sorted.
    pub thresholds_ha: Vec<Energy>,
    /// Inclusive coefficient-width minimum, default one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_bits: Option<u32>,
    /// Inclusive coefficient-width maximum, default 64. Without a rotation
    /// window the enclosing rotation width remains fixed and cost-only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_bits: Option<u32>,
    /// Opt-in minimum orbital width. Either rotation endpoint enables the
    /// rotation-aware search; the omitted minimum then defaults to three.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_rotation_bits: Option<u32>,
    /// Opt-in maximum orbital width, default 64 when only the minimum is given.
    /// Both endpoints absent preserves the coefficient-only search.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_rotation_bits: Option<u32>,
    /// Explicit preparation windows. Enables orbital-error accounting as well;
    /// missing orbital endpoints then default to 3..=64.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uniform_preparation: Option<super::uniform_preparation::Window>,
}

/// Exhaustive DF search history, retained whether or not a DF row exists.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DfAllocationInfo {
    /// Versioned native allocation algorithm.
    pub method: String,
    /// Requested algorithmic allowance, Hartree.
    pub target: f64,
    /// Inherited bounded factorization error, Hartree.
    pub fixed_bound: f64,
    /// Number of original factors before spectral thresholding.
    pub reference_rank: usize,
    /// Exact declared ordered C41 thresholds, Hartree.
    pub thresholds: Vec<f64>,
    /// Inclusive minimum coefficient width.
    pub min_bits: u32,
    /// Inclusive maximum coefficient width.
    pub max_bits: u32,
    /// Reference Givens width, retained on an unsuccessful search. Without a
    /// rotation window it is fixed across candidates and affects costs only.
    pub rotation_bits: u32,
    /// Inclusive rotation window, absent for legacy coefficient-only searches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_rotation_bits: Option<u32>,
    /// Inclusive rotation ceiling, present together with the minimum.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_rotation_bits: Option<u32>,
    /// Additional root/conditional preparation family, absent in legacy records.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uniform_preparation: Option<super::uniform_preparation::WindowInfo>,
    /// Threshold-major, coefficient-major candidates, then rotation-major when
    /// a rotation window is present. All requested combinations are retained.
    pub candidates: Vec<DfAllocationCandidate>,
    /// Chosen candidate index; None means no feasible representable candidate.
    pub selected: Option<usize>,
    /// Scope, scalar restoration and deterministic comparison conventions.
    pub convention: String,
}

/// One DF candidate's actual retained representation, bounds and logical cost.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DfAllocationCandidate {
    /// Index into the declared threshold family.
    pub threshold_index: usize,
    /// Applied C41 threshold, Hartree; not an energy-error bound.
    pub threshold: f64,
    /// Number of nonempty retained factors.
    pub rank: usize,
    /// Total retained eigenvalue count across those factors.
    pub eigenvectors: usize,
    /// Shared root/conditional coefficient keep-register width.
    pub coefficient_bits: u32,
    /// Actual angle width for rotation-aware candidates; absent in legacy rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation_bits: Option<u32>,
    /// Rotation-only bound in Hartree; absent for legacy or empty-factor rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation_bound: Option<f64>,
    /// Preparation widths and optional error; an empty factor set has no bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uniform_preparation: Option<DfAllocationPreparation>,
    /// Candidate normalization, Hartree; absent for unsupported empty factors.
    pub lambda: Option<f64>,
    /// Actual reconstructed-factor replacement bound at fixed h, Hartree.
    pub second_factorization_bound: f64,
    /// Additional normal-ordering shift from keeping T-prime fixed, Hartree.
    pub one_body_bound: f64,
    /// Finite coefficient bound, Hartree; absent for unsupported empty factors.
    pub coefficient_bound: Option<f64>,
    /// Fixed + second-factorization + one-body + coefficient, then rotation
    /// and uniform preparation when requested, in that order, Hartree.
    /// Absent means unsupported, not a zero error estimate.
    pub non_qpe_bound: Option<f64>,
    /// Positive remaining QPE allowance, Hartree; absent if unavailable.
    pub qpe_precision: Option<f64>,
    /// no_retained_factors, allowance_exhausted, cost_unavailable or feasible.
    /// A string permits forward-compatible readers; cache validation is strict.
    pub outcome: String,
    /// Logical cost, present only for feasible candidates.
    pub counts: Option<DfAllocationCounts>,
}

/// The same encoding-independent logical-count record used by SF allocation.
pub type DfAllocationCounts = super::allocation::SfAllocationCounts;

/// Preparation controls are retained even for unsupported empty-factor rows.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DfAllocationPreparation {
    /// Root angle width.
    pub root_bits: u32,
    /// Conditional angle width.
    pub conditional_bits: u32,
    /// Uniform-only bound in Hartree; None means unavailable, not zero.
    pub bound: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn request_round_trips_json_and_toml_without_reordering_thresholds() {
        let text = r"
algorithm_target_ha = 0.02
thresholds_ha = [0.0, 0.001, 0.03]
min_bits = 4
max_bits = 20
";
        let spec: DfAllocationSpec = toml::from_str(text).unwrap();
        assert_eq!(spec.algorithm_target_ha, Energy::hartree(0.02));
        assert_eq!(spec.thresholds_ha, [0.0, 0.001, 0.03].map(Energy::hartree));
        assert_eq!(spec.min_bits, Some(4));
        assert_eq!(spec.max_bits, Some(20));
        let encoded = serde_json::to_string(&spec).unwrap();
        assert_eq!(
            serde_json::from_str::<DfAllocationSpec>(&encoded).unwrap(),
            spec
        );
        let encoded = toml::to_string(&spec).unwrap();
        assert_eq!(toml::from_str::<DfAllocationSpec>(&encoded).unwrap(), spec);
    }

    #[test]
    fn request_rejects_unknown_fields_and_requires_an_explicit_family() {
        for value in [
            json!({"algorithm_target_ha":0.02}),
            json!({"thresholds_ha":[0.0]}),
            json!({"algorithm_target_ha":0.02,"thresholds_ha":[0.0],"typo":1}),
        ] {
            assert!(serde_json::from_value::<DfAllocationSpec>(value).is_err());
        }
    }

    #[test]
    fn omitted_widths_stay_omitted_until_resolution() {
        let value = json!({"algorithm_target_ha":0.02,"thresholds_ha":[0.0,0.01]});
        let spec: DfAllocationSpec = serde_json::from_value(value.clone()).unwrap();
        assert!(spec.min_bits.is_none() && spec.max_bits.is_none());
        assert!(spec.min_rotation_bits.is_none() && spec.max_rotation_bits.is_none());
        assert_eq!(serde_json::to_value(spec).unwrap(), value);
    }

    #[test]
    fn preparation_windows_are_strict_inputs_and_empty_candidate_bounds_stay_unavailable() {
        let mut value = json!({"algorithm_target_ha":1.0,"thresholds_ha":[0.0],"uniform_preparation":{
            "min_root_bits":3,"max_root_bits":4,"min_conditional_bits":5,"max_conditional_bits":6}});
        let spec: DfAllocationSpec = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(serde_json::to_value(&spec).unwrap(), value);
        assert_eq!(
            toml::from_str::<DfAllocationSpec>(&toml::to_string(&spec).unwrap()).unwrap(),
            spec
        );
        value["uniform_preparation"]["future"] = json!(true);
        assert!(serde_json::from_value::<DfAllocationSpec>(value.clone()).is_err());
        value["uniform_preparation"]
            .as_object_mut()
            .unwrap()
            .remove("future");
        value["uniform_preparation"]
            .as_object_mut()
            .unwrap()
            .remove("max_root_bits");
        assert!(serde_json::from_value::<DfAllocationSpec>(value).is_err());
        let mut row = candidate("no_retained_factors");
        row.uniform_preparation = Some(DfAllocationPreparation {
            root_bits: 3,
            conditional_bits: 5,
            bound: None,
        });
        let mut value = serde_json::to_value(&row).unwrap();
        assert!(value["uniform_preparation"]["bound"].is_null());
        value["uniform_preparation"]["future"] = json!(true);
        assert_eq!(
            serde_json::from_value::<DfAllocationCandidate>(value).unwrap(),
            row
        );
    }

    #[test]
    fn optional_rotation_window_round_trips_without_changing_legacy_documents() {
        let v = json!({"algorithm_target_ha":0.1,"thresholds_ha":[0.0,0.01],
            "min_rotation_bits":3,"max_rotation_bits":24});
        let spec: DfAllocationSpec = serde_json::from_value(v.clone()).unwrap();
        assert_eq!(spec.min_rotation_bits, Some(3));
        assert_eq!(spec.max_rotation_bits, Some(24));
        assert_eq!(serde_json::to_value(&spec).unwrap(), v);
        assert_eq!(
            toml::from_str::<DfAllocationSpec>(&toml::to_string(&spec).unwrap()).unwrap(),
            spec
        );
        let old = serde_json::to_value(candidate("feasible")).unwrap();
        assert!(old.get("rotation_bits").is_none() && old.get("rotation_bound").is_none());
        let mut future = old;
        future["rotation_bits"] = json!(8);
        future["rotation_bound"] = json!(0.001);
        future["future_angle_model"] = json!(true);
        let row: DfAllocationCandidate = serde_json::from_value(future).unwrap();
        assert_eq!(row.rotation_bits, Some(8));
        assert_eq!(row.rotation_bound, Some(0.001));
    }

    fn candidate(outcome: &str) -> DfAllocationCandidate {
        let empty = outcome == "no_retained_factors";
        let feasible = outcome == "feasible";
        DfAllocationCandidate {
            threshold_index: 0,
            threshold: 0.0,
            rank: usize::from(!empty),
            eigenvectors: if empty { 0 } else { 2 },
            coefficient_bits: 4,
            rotation_bits: None,
            rotation_bound: None,
            uniform_preparation: None,
            lambda: (!empty).then_some(2.0),
            second_factorization_bound: 0.001,
            one_body_bound: 0.002,
            coefficient_bound: (!empty).then_some(0.003),
            non_qpe_bound: (!empty).then_some(0.006),
            qpe_precision: (feasible || outcome == "cost_unavailable").then_some(0.014),
            outcome: outcome.into(),
            counts: feasible.then_some(DfAllocationCounts {
                toffolis_per_step: 100,
                steps: 10,
                toffolis: 1000,
                logical_qubits: 20,
                preparation_rotation_bits: 7,
            }),
        }
    }

    #[test]
    fn outcomes_preserve_unavailable_values_instead_of_fabricating_zero_bounds() {
        for outcome in [
            "no_retained_factors",
            "allowance_exhausted",
            "cost_unavailable",
            "feasible",
        ] {
            let row = candidate(outcome);
            let encoded = serde_json::to_value(&row).unwrap();
            let restored: DfAllocationCandidate = serde_json::from_value(encoded.clone()).unwrap();
            assert_eq!(restored, row);
            assert_eq!(encoded["counts"].is_null(), outcome != "feasible");
            if outcome == "no_retained_factors" {
                for key in [
                    "lambda",
                    "coefficient_bound",
                    "non_qpe_bound",
                    "qpe_precision",
                ] {
                    assert!(encoded[key].is_null());
                }
                assert_eq!(encoded["second_factorization_bound"], 0.001);
                assert_eq!(encoded["one_body_bound"], 0.002);
            }
        }
    }

    #[test]
    fn failed_history_round_trips_without_a_df_row_and_tolerates_future_fields() {
        let info = DfAllocationInfo {
            method: "test-model".into(),
            target: 0.02,
            fixed_bound: 0.0,
            reference_rank: 1,
            thresholds: vec![0.0],
            min_bits: 4,
            max_bits: 4,
            rotation_bits: 16,
            min_rotation_bits: None,
            max_rotation_bits: None,
            uniform_preparation: None,
            candidates: vec![candidate("no_retained_factors")],
            selected: None,
            convention: "test convention".into(),
        };
        let mut encoded = serde_json::to_value(&info).unwrap();
        encoded["future_metadata"] = json!({"version":2});
        encoded["candidates"][0]["future_metadata"] = json!(true);
        assert_eq!(
            serde_json::from_value::<DfAllocationInfo>(encoded.clone()).unwrap(),
            info
        );
        encoded["candidates"][0]["outcome"] = json!("future_outcome");
        let future: DfAllocationInfo = serde_json::from_value(encoded).unwrap();
        assert_eq!(future.candidates[0].outcome, "future_outcome");
        assert!(future.selected.is_none());
    }
}
