use super::*;
use serde_json::{Value, json};

#[test]
fn public_family_requires_windows_and_rejects_unknown_nested_controls() {
    let value = json!({"factories":[1,3],"levels":[1,2],"distances":[3,5],"data_distances":[3,7],"objective":"qubits"});
    let s: Spec = serde_json::from_value(value.clone()).unwrap();
    assert_eq!(s.max_candidates, 4096);
    let back: Spec = toml::from_str(&toml::to_string(&s).unwrap()).unwrap();
    assert_eq!(s, back);
    for name in [
        "factories",
        "levels",
        "distances",
        "data_distances",
        "objective",
    ] {
        let mut v = value.clone();
        v.as_object_mut().unwrap().remove(name);
        assert!(serde_json::from_value::<Spec>(v).is_err());
    }
    for name in ["unknown", "model"] {
        let mut v = value.clone();
        v[name] = json!({"unknown":1});
        assert!(serde_json::from_value::<Spec>(v).is_err());
    }
}

fn document(status: &str) -> Value {
    let controls = json!({"logical_qubits":9_007_199_254_740_993_u64,"toffolis":2,
        "injection_error":0.001,"target_failure":0.01,"max_levels":3,
        "max_distance":255,"toffoli_steps":1,"error_rate":0.001,
        "cycle_seconds":0.000_001,"threshold":0.01,"prefactor":0.1,
        "factories":[1,4],"levels":[1,2],"distances":[3,5],
        "data_distances":[3,7],"max_candidates":4096,"objective":"qubits",
        "max_qubits":18_446_744_073_709_551_615_u64,"max_expected_seconds":null});
    let lane = json!({"distance":3,"levels":1,"states":4});
    let bounds = json!({"lower":-0.0,"upper":1.000_000_000_000_000_2});
    let profile = json!({"protocol":{"input_error":0.001,"acceptance":0.98,
        "output_error":0.000_000_035,"expected_steps_per_output":11.2,
        "expected_raw_states_per_output":15.3},"variance_steps_per_output":1.2,
        "four_state_steps":bounds});
    let resources = json!({"data_tiles":11,"ready_tiles":4,"data_and_ready_qubits":270,
        "lanes":[{"lane":lane,"profiles":[profile],"tiles":11,"qubits":198,
            "mean_cycles_per_barrier":132.0,"variance_cycles_per_barrier":0.0,
            "t_states":8,"expected_raw_states":120.0,"magic_state_failure_estimate":0.0,
            "logical_failure_upper_estimate":0.0}],
        "total_qubits":468,"t_states":8,"expected_raw_states":120.0,
        "expected_factory_cycles":bounds,"expected_code_cycles":bounds,
        "expected_seconds":bounds,"data_logical_failure_upper_estimate":0.0,
        "magic_state_failure_estimate":0.0,"logical_failure_upper_estimate":0.0,
        "total_failure_upper_estimate":0.0,"meets_target":status!="failure_target"});
    let outcome = match status {
        "above_threshold" => json!({"status":status}),
        "limited" => {
            json!({"status":status,"resources":resources,"qubits":true,"expected_time":false})
        }
        _ => json!({"status":status,"resources":resources}),
    };
    json!({"method":"test","controls":controls,"candidates":[{
        "data_distance":3,"lanes":[lane],"outcome":outcome}],
        "selected":null,"frontier":[],"convention":"test, not a validated physical record"})
}

fn additive(v: &mut Value) {
    match v {
        Value::Object(m) => {
            for value in m.values_mut() {
                additive(value);
            }
            m.insert("future".into(), json!(true));
        }
        Value::Array(a) => a.iter_mut().for_each(additive),
        _ => (),
    }
}

#[test]
fn all_outcomes_round_trip_with_additive_nested_fields_and_exact_large_integers() {
    for status in ["feasible", "limited", "failure_target", "above_threshold"] {
        let original: Info = serde_json::from_value(document(status)).unwrap();
        let mut v = document(status);
        additive(&mut v);
        let parsed: Info = serde_json::from_value(v).unwrap();
        assert_eq!(parsed, original);
        let back: Info = serde_json::from_str(&serde_json::to_string(&parsed).unwrap()).unwrap();
        assert_eq!(back, original);
        assert_eq!(back.controls.logical_qubits, 9_007_199_254_740_993);
        assert_eq!(back.controls.max_qubits, Some(u64::MAX));
        if let Outcome::Feasible { resources }
        | Outcome::Limited { resources, .. }
        | Outcome::FailureTarget { resources } = back.candidates[0].outcome.clone()
        {
            assert_eq!(
                resources.expected_seconds.lower.to_bits(),
                (-0.0_f64).to_bits()
            );
            assert_eq!(
                resources.expected_seconds.upper.to_bits(),
                1.000_000_000_000_000_2_f64.to_bits()
            );
        }
    }
}

#[test]
fn malformed_tags_and_missing_nested_physics_are_not_silently_defaulted() {
    for case in 0..7 {
        let mut v = document("failure_target");
        match case {
            0 => v["candidates"][0]["outcome"]["status"] = json!("unknown"),
            1 => {
                v["candidates"][0]["outcome"]
                    .as_object_mut()
                    .unwrap()
                    .remove("resources");
            }
            2 => {
                v["candidates"][0]["outcome"]["resources"]
                    .as_object_mut()
                    .unwrap()
                    .remove("meets_target");
            }
            3 => {
                v["candidates"][0]["lanes"][0]
                    .as_object_mut()
                    .unwrap()
                    .remove("states");
            }
            4 => {
                v["controls"]
                    .as_object_mut()
                    .unwrap()
                    .remove("data_distances");
            }
            5 => {
                v["controls"]
                    .as_object_mut()
                    .unwrap()
                    .remove("max_candidates");
            }
            _ => {
                v["candidates"][0]["outcome"]["resources"]["lanes"][0]
                    .as_object_mut()
                    .unwrap()
                    .remove("profiles");
            }
        }
        assert!(serde_json::from_value::<Info>(v).is_err());
    }
}
