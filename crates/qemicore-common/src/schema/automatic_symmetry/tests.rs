use super::*;
use serde_json::{Value, json};

// Distinct values expose swapped/omitted controls without claiming this small
// wire fixture supplies sufficient native work for any particular crystal.
pub(super) fn fixture() -> Value {
    json!({
        "workspace_bytes": 1_073_741_824_u64,
        "policy": {
            "max_principal_strain": 0.01,
            "max_site_displacement_bohr": 0.012,
            "validation_tolerance_bohr": 1e-9,
            "translations": {
                "site_pairs": 11, "image_trials": 12, "bijection_trials": 13,
                "actions": 14, "extension_trials": 15, "product_work": 16, "groups": 17
            },
            "frames": { "max_groups": 18, "max_products": 19 },
            "searches": {
                "max_frames": 20,
                "search": {
                    "rotations": { "vector_trials": 21, "rotation_trials": 22 },
                    "site_pairs": 23, "image_trials": 24, "bijection_trials": 25,
                    "actions": 26, "extension_trials": 27, "product_work": 28, "groups": 29
                }
            },
            "fitting": {
                "max_frames": 30, "max_groups": 31, "iterations_per_group": 32,
                "max_iterations": 33, "max_products": 34, "max_pair_tests": 35,
                "max_rows": 36, "max_reductions": 37,
                "projector": { "max_coordinates": 38, "max_rank": 39 }
            },
            "cross_validation": {
                "max_frames": 40, "max_groups": 41, "max_donors": 42,
                "max_checks": 43, "max_products": 44, "max_pair_tests": 45
            },
            "selection": {
                "max_frames": 46, "max_groups": 47, "max_products": 48,
                "max_pair_tests": 49, "max_comparisons": 50,
                "per_comparison": {
                    "max_rotation_tests": 51, "max_cosets": 52, "max_coset_pair_tests": 53,
                    "max_expanded_operations": 54,
                    "origin": {
                        "max_source_operations": 55, "max_target_operations": 56,
                        "max_candidates": 57, "max_pair_tests": 58
                    }
                }
            }
        }
    })
}

fn visit(value: &Value, path: &str, objects: &mut Vec<String>, fields: &mut Vec<String>) {
    if let Some(object) = value.as_object() {
        objects.push(path.into());
        for (key, value) in object {
            let field = format!("{path}/{key}");
            fields.push(field.clone());
            visit(value, &field, objects, fields);
        }
    }
}

#[test]
fn complete_controls_round_trip_json_and_toml_without_defaults_or_policy_loss() {
    let value = fixture();
    let spec: Spec = serde_json::from_value(value.clone()).unwrap();
    assert_eq!(serde_json::to_value(spec).unwrap(), value);
    let text = serde_json::to_string(&spec).unwrap();
    assert_eq!(serde_json::from_str::<Spec>(&text).unwrap(), spec);
    let text = toml::to_string(&spec).unwrap();
    assert_eq!(toml::from_str::<Spec>(&text).unwrap(), spec);
    let settings = Settings::from(spec.policy);
    assert_eq!(serde_json::to_value(settings).unwrap(), value["policy"]);
    let text = toml::to_string(&settings).unwrap();
    assert_eq!(toml::from_str::<Settings>(&text).unwrap(), settings);
}

#[test]
fn every_declared_request_field_is_required_and_every_object_rejects_unknown_keys() {
    let value = fixture();
    let (mut objects, mut fields) = (Vec::new(), Vec::new());
    visit(&value, "", &mut objects, &mut fields);
    assert_eq!(objects.len(), 13);
    assert_eq!(fields.len(), 64);
    for field in fields {
        let mut omitted = value.clone();
        let (parent, name) = field.rsplit_once('/').unwrap();
        omitted
            .pointer_mut(parent)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .remove(name);
        assert!(
            serde_json::from_value::<Spec>(omitted).is_err(),
            "omitted {field}"
        );
    }
    for object in objects {
        let mut extra = value.clone();
        extra
            .pointer_mut(&object)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert("unexpected_control".into(), json!(true));
        assert!(
            serde_json::from_value::<Spec>(extra).is_err(),
            "extra key at {object}"
        );
    }
}

#[test]
fn every_result_setting_level_accepts_additive_fields_without_changing_known_values() {
    let policy = fixture()["policy"].clone();
    let (mut objects, mut fields) = (Vec::new(), Vec::new());
    visit(&policy, "", &mut objects, &mut fields);
    assert_eq!(objects.len(), 12);
    for object in objects {
        let mut future = policy.clone();
        future
            .pointer_mut(&object)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert(
                "future_setting_metadata".into(),
                json!({"extra": [1, 2, 3]}),
            );
        let settings: Settings = serde_json::from_value(future).unwrap();
        assert_eq!(
            serde_json::to_value(settings).unwrap(),
            policy,
            "at {object}"
        );
    }
}

#[test]
fn every_integer_ceiling_keeps_its_declared_unsigned_width_without_float_rounding() {
    let value = fixture();
    let (mut objects, mut fields) = (Vec::new(), Vec::new());
    visit(&value, "", &mut objects, &mut fields);
    for path in fields {
        if value.pointer(&path).unwrap().as_u64().is_none() {
            continue;
        }
        let mut negative = value.clone();
        *negative.pointer_mut(&path).unwrap() = json!(-1);
        assert!(
            serde_json::from_value::<Spec>(negative).is_err(),
            "negative {path}"
        );
        let mut largest = value.clone();
        let ceiling = if path.ends_with("/iterations_per_group") {
            u64::from(u32::MAX)
        } else {
            u64::MAX
        };
        *largest.pointer_mut(&path).unwrap() = json!(ceiling);
        let spec: Spec = serde_json::from_value(largest.clone()).unwrap();
        assert_eq!(serde_json::to_value(spec).unwrap(), largest, "width {path}");
        assert_eq!(
            serde_json::to_value(Settings::from(spec.policy)).unwrap(),
            largest["policy"]
        );
    }
    let mut overflow = value;
    overflow["policy"]["fitting"]["iterations_per_group"] = json!(u64::from(u32::MAX) + 1);
    assert!(serde_json::from_value::<Spec>(overflow).is_err());
}

#[test]
fn workspace_quota_is_serialized_but_is_not_a_scientific_result_setting() {
    let original: Spec = serde_json::from_value(fixture()).unwrap();
    let changed = Spec {
        workspace_bytes: original.workspace_bytes + 1,
        ..original
    };
    assert_ne!(
        serde_json::to_value(original).unwrap(),
        serde_json::to_value(changed).unwrap()
    );
    assert_eq!(
        Settings::from(original.policy),
        Settings::from(changed.policy)
    );
    let settings = serde_json::to_value(Settings::from(changed.policy)).unwrap();
    assert!(settings.get("workspace_bytes").is_none());
}

fn job() -> crate::schema::job::JobSpec {
    crate::schema::job::JobSpec::from_toml(include_str!(
        "../../../../../doc/examples/automatic-symmetry.toml"
    ))
    .unwrap()
}

#[test]
fn ordinary_job_preserves_quota_in_json_and_toml_but_excludes_only_it_from_identity() {
    use crate::{
        hash::content_hash,
        schema::{job::JobSpec, version::JOB_SCHEMA},
    };
    let original = job();
    let hash = original.content_hash().unwrap();
    let mut value = serde_json::to_value(&original).unwrap();
    value["cell"]["automatic_symmetry"]
        .as_object_mut()
        .unwrap()
        .remove("workspace_bytes");
    assert_eq!(content_hash(&value, JOB_SCHEMA).unwrap(), hash);
    for quota in [1, 1 << 30, u64::MAX] {
        let mut changed = original.clone();
        changed
            .cell
            .as_mut()
            .unwrap()
            .automatic_symmetry
            .as_mut()
            .unwrap()
            .workspace_bytes = quota;
        assert_eq!(changed.content_hash().unwrap(), hash);
        let text = changed.to_json().unwrap();
        let recovered = JobSpec::from_json(&text).unwrap();
        assert_eq!(recovered, changed);
        assert_eq!(
            serde_json::from_str::<Value>(&text).unwrap()["cell"]["automatic_symmetry"]["workspace_bytes"],
            quota
        );
    }
    let text = toml::to_string(&original).unwrap();
    assert_eq!(JobSpec::from_toml(&text).unwrap(), original);
    assert!(text.contains("workspace_bytes = 67108864"));
    assert_eq!(
        original.content_hash().unwrap(),
        hash,
        "hashing never mutates request"
    );
}

#[test]
fn every_automatic_physical_and_work_policy_leaf_changes_ordinary_job_identity() {
    use crate::schema::job::JobSpec;
    let original = job();
    let hash = original.content_hash().unwrap();
    let value = serde_json::to_value(&original).unwrap();
    let mut objects = Vec::new();
    let mut fields = Vec::new();
    let path = "/cell/automatic_symmetry/policy";
    visit(
        value.pointer(path).unwrap(),
        path,
        &mut objects,
        &mut fields,
    );
    let leaves: Vec<_> = fields
        .into_iter()
        .filter(|p| !value.pointer(p).unwrap().is_object())
        .collect();
    assert_eq!(leaves.len(), 51);
    for path in leaves {
        let mut changed = value.clone();
        let field = changed.pointer_mut(&path).unwrap();
        *field = if let Some(integer) = field.as_u64() {
            json!(integer + 1)
        } else {
            json!(field.as_f64().unwrap() * 2.)
        };
        let changed: JobSpec = serde_json::from_value(changed).unwrap();
        assert_ne!(
            changed.content_hash().unwrap(),
            hash,
            "scientific field {path}"
        );
    }
}

#[test]
fn absent_automatic_option_preserves_legacy_identity_and_strict_requests_do_not_drop_typos() {
    use crate::{
        hash::content_hash,
        schema::{job::JobSpec, version::JOB_SCHEMA},
    };
    let mut legacy = job();
    legacy.cell.as_mut().unwrap().automatic_symmetry = None;
    assert_eq!(
        legacy.content_hash().unwrap(),
        content_hash(&legacy, JOB_SCHEMA).unwrap()
    );
    let mut value = serde_json::to_value(&legacy).unwrap();
    assert!(value["cell"].get("automatic_symmetry").is_none());
    value["cell"]["automatic_symmetry"] = Value::Null;
    let explicit: JobSpec = serde_json::from_value(value).unwrap();
    assert_eq!(
        explicit.content_hash().unwrap(),
        legacy.content_hash().unwrap()
    );
    let mut value = serde_json::to_value(job()).unwrap();
    value["cell"]["automatic_symmetry"]["unexpected"] = json!(1);
    assert!(serde_json::from_value::<JobSpec>(value).is_err());
}
