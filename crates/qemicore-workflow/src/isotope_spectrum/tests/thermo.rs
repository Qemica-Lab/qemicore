use super::*;

fn job() -> JobSpec {
    JobSpec::from_toml(include_str!(
        "../../../../../doc/examples/isotope-thermo.toml"
    ))
    .unwrap()
}

#[test]
fn thermal_controls_are_identity_bearing_canonical_and_optional() {
    let spec = job();
    let full = crate::settings::canonical_spec(&spec).unwrap();
    let hash = full.content_hash().unwrap();
    assert_eq!(
        hash,
        crate::settings::canonical_spec(&full)
            .unwrap()
            .content_hash()
            .unwrap()
    );
    let mut wire = serde_json::to_value(&spec).unwrap();
    let controls = wire["engine"]["isotope_spectrum"]["thermo"]
        .as_object()
        .unwrap()
        .clone();
    for (name, value) in controls {
        let mut changed = wire.clone();
        // Larger ceilings remain admitted, so each changed key reaches identity.
        changed["engine"]["isotope_spectrum"]["thermo"][&name] = if value.is_u64() {
            json!(value.as_u64().unwrap() + 1)
        } else {
            json!(value.as_f64().unwrap() * 2.)
        };
        if name == "max_group_order" {
            changed["engine"]["isotope_spectrum"]["thermo"]["max_action_applications"] = json!(12);
            changed["engine"]["isotope_spectrum"]["thermo"]["max_symmetry_work"] = json!(1620);
        }
        let changed = JobSpec::from_json(&changed.to_string()).unwrap();
        assert_ne!(
            hash,
            crate::settings::canonical_spec(&changed)
                .unwrap()
                .content_hash()
                .unwrap(),
            "{name}"
        );
    }
    let mut legacy = spec.clone();
    legacy.engine.isotope_spectrum.as_mut().unwrap().thermo = None;
    let old = crate::settings::canonical_spec(&legacy).unwrap();
    assert!(
        serde_json::to_value(&old).unwrap()["engine"]["isotope_spectrum"]
            .get("thermo")
            .is_none()
    );
    assert_ne!(hash, old.content_hash().unwrap());
    for key in [
        "hessian_relative_tolerance",
        "frequency_tolerance_cm1",
        "inertia_relative_tolerance",
        "energy_tolerance_hartree",
        "entropy_tolerance_hartree_per_kelvin",
    ] {
        wire["engine"]["isotope_spectrum"]["thermo"][key] = json!(-0.0);
        let a = crate::settings::canonical_spec(&JobSpec::from_json(&wire.to_string()).unwrap())
            .unwrap();
        wire["engine"]["isotope_spectrum"]["thermo"][key] = json!(0.0);
        let b = crate::settings::canonical_spec(&JobSpec::from_json(&wire.to_string()).unwrap())
            .unwrap();
        assert_eq!(a.content_hash().unwrap(), b.content_hash().unwrap());
    }
}

#[test]
fn all_thermal_work_and_numeric_controls_are_checked_before_electronic_work() {
    let spec = job();
    let wire = serde_json::to_value(&spec).unwrap();
    let controls = wire["engine"]["isotope_spectrum"]["thermo"]
        .as_object()
        .unwrap();
    for (key, original) in controls {
        let mut bad = wire.clone();
        bad["engine"]["isotope_spectrum"]["thermo"][key] = if original.is_u64() {
            json!(0)
        } else {
            json!(-1.)
        };
        let bad = JobSpec::from_json(&bad.to_string()).unwrap();
        assert!(crate::plan(&bad, u64::MAX).is_err(), "{key}");
    }
    for (key, value) in [
        ("max_action_applications", 7),
        ("max_symmetry_work", 1295),
        ("max_group_order", 65537),
    ] {
        let mut bad = wire.clone();
        bad["engine"]["isotope_spectrum"]["thermo"][key] = json!(value);
        assert!(crate::plan(&JobSpec::from_json(&bad.to_string()).unwrap(), u64::MAX).is_err());
    }
    let mut bad = wire;
    bad["engine"]["isotope_spectrum"]["thermo"]["unknown"] = json!(true);
    assert!(JobSpec::from_json(&bad.to_string()).is_err());
    let mut rotor = spec;
    rotor.engine.thermo.as_mut().unwrap().rotors = Some(
        serde_json::from_value(json!([{
            "mode":0,"inertia_au":1000.,"offset_hartree":0.,"coefficients_hartree":[],
            "symmetry":1,"cutoffs":[4,8,12],"tolerances":{
                "energy_hartree":1e-8,"entropy_hartree_per_kelvin":1e-10,
                "heat_capacity_hartree_per_kelvin":1e-10,"log_partition":1e-8,"tail_ratio":1e-8
            }
        }]))
        .unwrap(),
    );
    assert!(
        validate_request(&rotor)
            .unwrap_err()
            .to_string()
            .contains("rotor replacements")
    );
}

#[test]
fn thermal_native_wire_and_hostile_cache_bounds_are_additional() {
    let spec = job();
    let mut old = spec.clone();
    old.engine.isotope_spectrum.as_mut().unwrap().thermo = None;
    let mol = crate::settings::molecule_of(&spec).unwrap();
    let request = spec.engine.isotope_spectrum.as_ref().unwrap();
    let native = super::super::thermo::workspace_bytes(&spec, &mol, request).unwrap();
    let payload = super::super::thermo::payload_bytes(&mol, request).unwrap();
    assert_eq!(
        payload,
        (8 << 20) + 4096 * 2 * 3 + 4 * (16384 + 256 * 2 + 256 * 2)
    );
    assert_eq!(
        cache_payload_bytes(&spec).unwrap(),
        cache_payload_bytes(&old).unwrap() + payload
    );
    assert_eq!(
        memory::execution_bytes(&spec, &mol).unwrap(),
        memory::execution_bytes(&old, &mol).unwrap() + native + 2 * payload
    );
    assert_eq!(
        crate::plan(&spec, u64::MAX).unwrap().memory.required_bytes,
        crate::plan(&old, u64::MAX).unwrap().memory.required_bytes + native + 67 * payload
    );
}
