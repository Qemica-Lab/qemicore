use super::*;
use serde_json::json;

fn controls() -> serde_json::Value {
    json!({"logical_qubits":10,"toffolis":0,"injection_error":-0.0,
        "target_failure":0.01,"max_levels":3,"max_distance":255,"toffoli_steps":1,
        "error_rate":0.0,"cycle_seconds":0.000_001,"threshold":0.01,"prefactor":0.1,
        "factories":[1,4],"levels":[1,3],"distances":[3,255],"objective":"qubits",
        "max_qubits":null,"max_expected_seconds":null,"future_control":true})
}

fn resources() -> serde_json::Value {
    let bounds = json!({"lower":-0.0,"upper":0.0,"future_bound":true});
    json!({"factories":0,"levels":0,"distance":3,"t_states":0,"data_tiles":10,
        "factory_tiles":0,"buffer_tiles":0,"total_qubits":180,
        "expected_seconds":bounds,"expected_factory_seconds":bounds,"expected_code_cycles":bounds,
        "expected_raw_states":0.0,"output_error":0.0,"magic_state_failure_estimate":0.0,
        "logical_failure_upper_estimate":0.0,"total_failure_upper_estimate":0.0,
        "target_failure":0.01,"level_profiles":[],"future_resources":true})
}

#[test]
fn all_outcomes_round_trip_with_additive_fields_and_explicit_absence() {
    let outcomes = [
        json!({"status":"feasible","resources":resources(),"future_outcome":true}),
        json!({"status":"limited","resources":resources(),"qubits":true,"expected_time":false}),
        json!({"status":"above_threshold"}),
        json!({"status":"failure_target"}),
    ];
    let candidates: Vec<_> = outcomes.into_iter().map(|outcome| {
        json!({"factories":1,"level":1,"distance":3,"outcome":outcome,"future_candidate":true})
    }).collect();
    let r: Info = serde_json::from_value(json!({"method":"test/1","controls":controls(),
        "candidates":candidates,"selected":null,"frontier":[],"convention":"test only",
        "future_record":true}))
    .unwrap();
    let json = serde_json::to_string(&r).unwrap();
    let toml = toml::to_string(&r).unwrap();
    for back in [
        serde_json::from_str::<Info>(&json).unwrap(),
        toml::from_str::<Info>(&toml).unwrap(),
    ] {
        assert_eq!(back, r);
        assert!(back.selected.is_none() && back.frontier.is_empty());
        assert!(back.controls.max_qubits.is_none() && back.controls.max_expected_seconds.is_none());
        assert_eq!(
            back.controls.injection_error.to_bits(),
            (-0.0_f64).to_bits()
        );
        let Outcome::Feasible { resources } = &back.candidates[0].outcome else {
            panic!()
        };
        assert_eq!(
            resources.expected_seconds.lower.to_bits(),
            (-0.0_f64).to_bits()
        );
    }
}

#[test]
fn costs_and_limited_reasons_are_required_and_unknown_status_is_refused() {
    for v in [
        json!({"status":"feasible"}),
        json!({"status":"limited","resources":resources(),"qubits":true}),
        json!({"status":"unknown"}),
        json!({"status":"feasible","resources":{"total_qubits":10}}),
    ] {
        assert!(serde_json::from_value::<Outcome>(v).is_err());
    }
    let mut c = controls();
    c["objective"] = json!("expected_seconds");
    c["max_qubits"] = json!(u64::MAX);
    c["max_expected_seconds"] = json!(0.0);
    let c: Controls = serde_json::from_value(c).unwrap();
    assert_eq!(c.objective, Objective::ExpectedSeconds);
    assert_eq!(c.max_qubits, Some(u64::MAX));
    assert_eq!(
        c.max_expected_seconds.map(f64::to_bits),
        Some(0.0_f64.to_bits())
    );
    let mut bad = controls();
    bad["objective"] = json!("runtime_deadline");
    assert!(serde_json::from_value::<Controls>(bad).is_err());
}

#[test]
fn nested_preparation_moments_and_large_integer_costs_round_trip_in_json() {
    let mut r = resources();
    let value = f64::from_bits(0.001_f64.to_bits() + 1);
    r["total_qubits"] = json!(u64::MAX - 1);
    r["level_profiles"] = json!([{
        "protocol":{"input_error":value,"acceptance":0.999,"output_error":1e-20,
            "expected_steps_per_output":11.5,"expected_raw_states_per_output":15.5,
            "future_protocol":true},
        "variance_steps_per_output":value,
        "four_state_steps":{"lower":12.0,"upper":13.0},"future_profile":true
    }]);
    let parsed: Outcome = serde_json::from_value(json!({"status":"limited","resources":r,
        "qubits":false,"expected_time":true}))
    .unwrap();
    let back: Outcome = serde_json::from_str(&serde_json::to_string(&parsed).unwrap()).unwrap();
    assert_eq!(parsed, back);
    let Outcome::Limited {
        resources,
        qubits,
        expected_time,
    } = back
    else {
        panic!()
    };
    assert!(!qubits && expected_time);
    assert_eq!(resources.total_qubits, u64::MAX - 1);
    assert_eq!(
        resources.level_profiles[0].protocol.input_error.to_bits(),
        value.to_bits()
    );
    assert_eq!(
        resources.level_profiles[0]
            .variance_steps_per_output
            .to_bits(),
        value.to_bits()
    );
}
