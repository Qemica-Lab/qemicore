//! Opt-in per-encoding logical counts and an Azure-named logical-counts export.
use serde::{Deserialize, Serialize};

/// Exact integer bookkeeping over one encoding row's final logical totals.
///
/// Additive: omission of `task.encoding.logical_counts` leaves the row
/// unchanged. Nothing here is compiled; every figure is arithmetic on the
/// row's own Toffoli and logical-qubit counts and the resource-level system
/// register. Result readers accept additive future fields.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "LogicalCountsInfo"))]
pub struct Info {
    /// State register: one qubit per spin orbital of the costed Hamiltonian.
    pub system_qubits: u64,
    /// Every other costed logical qubit, `logical_qubits - system_qubits`.
    pub ancilla_qubits: u64,
    /// The row's whole costed register, ancillas included.
    pub logical_qubits: u64,
    /// The row's Toffoli count for the whole computation.
    pub toffolis: u64,
    /// T gates under the declared four-T Toffoli gadget.
    pub t_count: u64,
    /// T-depth of the fully serial schedule of that gadget: an upper figure
    /// for schedules of the same gadgets, not a compiled or minimal T-depth.
    pub t_depth_serial: u64,
    /// Fewest layers of register-disjoint Toffolis the register width allows.
    /// A width count, not a T-depth lower bound.
    pub width_layer_count: u64,
    /// The same counts under the Azure Quantum Resource Estimator's key names.
    pub azure: Azure,
    /// Declared gadget, conventions, sources and omissions.
    pub model: String,
}

/// Logical-counts export for the Azure Quantum Resource Estimator's
/// known-estimates input, with the three values its published formulas derive.
///
/// No estimator was run: this is a naming and formula convention only.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Azure {
    /// The input object, under the estimator's own key names.
    pub counts: AzureCounts,
    /// Estimator input keys deliberately not written, rather than set to zero.
    pub omitted: Vec<String>,
    /// The dated release the key names above are pinned to.
    pub key_names: String,
    /// Layout tiles `2Q + ceil(sqrt(8Q)) + 1` for `Q = numQubits`.
    pub layout_qubits: u64,
    /// `3 * cczCount`: a lower bound on the estimator's minimum logical time
    /// steps, because the uncounted measurement term is not included.
    pub logical_time_steps_lower: u64,
    /// `4 * cczCount`: T states consumed, with no rotations or T gates exported.
    pub t_states: u64,
}

/// The estimator's `LogicalCounts` keys this export writes.
///
/// `measurementCount` is absent rather than zero: the cited costings do not
/// count measurements, and a zero would assert that there are none.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct AzureCounts {
    /// The row's whole costed register.
    #[serde(rename = "numQubits")]
    pub num_qubits: u64,
    /// Explicit T gates: zero, the cited costings are in Toffolis.
    #[serde(rename = "tCount")]
    pub t_count: u64,
    /// Arbitrary-angle rotations: zero, rotations are costed in Toffolis.
    #[serde(rename = "rotationCount")]
    pub rotation_count: u64,
    /// Layers holding an arbitrary-angle rotation: zero, as above.
    #[serde(rename = "rotationDepth")]
    pub rotation_depth: u64,
    /// The row's Toffoli count.
    #[serde(rename = "cczCount")]
    pub ccz_count: u64,
    /// Separately counted CCiX gates: zero, every Toffoli is under `cczCount`.
    #[serde(rename = "ccixCount")]
    pub ccix_count: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn document() -> serde_json::Value {
        json!({"system_qubits":4,"ancilla_qubits":6,"logical_qubits":10,"toffolis":7,
            "t_count":28,"t_depth_serial":7,"width_layer_count":3,
            "azure":{"counts":{"numQubits":10,"tCount":0,"rotationCount":0,"rotationDepth":0,
                "cczCount":7,"ccixCount":0},"omitted":["measurementCount"],
                "key_names":"test release","layout_qubits":30,"logical_time_steps_lower":21,
                "t_states":28},
            "model":"test model"})
    }

    #[test]
    fn the_export_serializes_under_the_estimator_key_names_only() {
        let info: Info = serde_json::from_value(document()).unwrap();
        let back = serde_json::to_value(&info).unwrap();
        assert_eq!(back, document());
        let counts = back["azure"]["counts"].as_object().unwrap();
        let mut keys: Vec<&str> = counts.keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            [
                "ccixCount",
                "cczCount",
                "numQubits",
                "rotationCount",
                "rotationDepth",
                "tCount"
            ]
        );
        assert!(!counts.contains_key("measurementCount"));
    }

    #[test]
    fn results_accept_additive_fields_and_refuse_missing_counts() {
        let mut future = document();
        future["future"] = json!(true);
        future["azure"]["future"] = json!(1);
        future["azure"]["counts"]["measurementCount"] = json!(5);
        let info: Info = serde_json::from_value(future).unwrap();
        // An unknown key is read past, never invented on the way back out.
        assert_eq!(serde_json::to_value(&info).unwrap(), document());
        for missing in ["t_count", "azure", "model"] {
            let mut bad = document();
            bad.as_object_mut().unwrap().remove(missing);
            assert!(serde_json::from_value::<Info>(bad).is_err(), "{missing}");
        }
        let mut bad = document();
        bad["azure"]["counts"]
            .as_object_mut()
            .unwrap()
            .remove("cczCount");
        assert!(serde_json::from_value::<Info>(bad).is_err());
    }
}
