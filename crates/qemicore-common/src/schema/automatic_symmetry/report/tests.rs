use super::*;
use crate::hash::content_hash;
use serde_json::{Value, json};

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Scalar {
    integer: ExactInteger,
}

#[test]
fn exact_integer_full_domain_round_trips_text_value_toml_and_hash_without_rounding() {
    let values = [
        i128::MIN,
        i128::MIN + 1,
        -1,
        0,
        1,
        (1_i128 << 53) - 1,
        1_i128 << 53,
        (1_i128 << 53) + 1,
        i128::from(u64::MAX),
        i128::from(u64::MAX) + 1,
        i128::MAX - 1,
        i128::MAX,
    ];
    let mut hashes = Vec::new();
    for integer in values {
        let scalar = Scalar {
            integer: integer.into(),
        };
        assert_eq!(i128::from(scalar.integer), integer);
        let value = serde_json::to_value(&scalar).unwrap();
        assert_eq!(value["integer"], integer.to_string());
        assert_eq!(
            serde_json::from_value::<Scalar>(value.clone()).unwrap(),
            scalar
        );
        let text = serde_json::to_string(&scalar).unwrap();
        assert_eq!(serde_json::from_str::<Scalar>(&text).unwrap(), scalar);
        let text = toml::to_string(&scalar).unwrap();
        let recovered: Scalar = toml::from_str(&text).unwrap();
        assert_eq!(recovered, scalar);
        let hash = content_hash(&scalar, SCHEMA).unwrap();
        assert_eq!(content_hash(&recovered, SCHEMA).unwrap(), hash);
        assert_eq!(content_hash(&value, SCHEMA).unwrap(), hash);
        assert!(
            !hashes.contains(&hash),
            "distinct integer {integer} collided"
        );
        hashes.push(hash);
    }
}

#[test]
fn exact_integer_rejects_noncanonical_spelling_overflow_and_numeric_coercion() {
    for spelling in [
        "",
        "-",
        "+",
        "+1",
        "00",
        "01",
        "-01",
        "-0",
        " 1",
        "1 ",
        "\n1",
        "1.0",
        "1e3",
        "0x10",
        "1_000",
        "１",
        "−1",
        "NaN",
        "inf",
        "170141183460469231731687303715884105728",
        "-170141183460469231731687303715884105729",
        "00000000000000000000000000000000000000000",
    ] {
        let value = json!({ "integer": spelling });
        assert!(
            serde_json::from_value::<Scalar>(value.clone()).is_err(),
            "{spelling:?}"
        );
        assert!(serde_json::from_str::<Scalar>(&value.to_string()).is_err());
        let text = toml::to_string(&value).unwrap();
        assert!(toml::from_str::<Scalar>(&text).is_err());
    }
    for value in [
        json!(0),
        json!(-1),
        json!(1.0),
        json!(true),
        json!(null),
        json!([]),
        json!({}),
    ] {
        assert!(serde_json::from_value::<ExactInteger>(value.clone()).is_err());
        assert!(serde_json::from_str::<ExactInteger>(&value.to_string()).is_err());
    }
    for text in [
        "integer = 0",
        "integer = -1",
        "integer = 1.0",
        "integer = true",
        "integer = []",
    ] {
        assert!(toml::from_str::<Scalar>(text).is_err());
    }
    // Reject an oversized token before attempting integer parsing/formatting.
    assert!(serde_json::from_value::<ExactInteger>(json!("1".repeat(4096))).is_err());
}

fn physical() -> Value {
    json!({
        "products": 11, "principal_strain": 0.001,
        "max_site_displacement_bohr": 0.002, "transport_residual_bohr": 1e-10,
        "site_residual_bohr": 2e-10, "product_residual_bohr": 3e-10
    })
}

fn basis() -> Value {
    json!({ "numerator": [[1,0,0],[0,2,0],[0,0,2]], "multiplicity": 2,
        "coordinate_transform": [[2,0,0],[0,1,0],[0,0,1]] })
}

fn action_work(start: u64) -> Value {
    json!({ "vector_trials": start, "rotation_trials": start + 1,
        "site_pairs": start + 2, "image_trials": start + 3,
        "bijection_trials": start + 4, "extension_trials": start + 5,
        "product_work": start + 6 })
}

fn containment_work(start: u64) -> Value {
    json!({ "rotation_tests": start, "coset_generations": start + 1,
        "coset_pair_tests": start + 2, "expanded_operations": start + 3,
        "origin_candidates": start + 4, "origin_pair_tests": start + 5 })
}

// A wire-contract fixture, not claimed as the output of a physical search.
// Distinct values make accidental omission/renaming/coercion visible.
fn fixture() -> Value {
    let donor = json!({"frame": 0, "group": 0});
    let target = json!({"frame": 0, "group": 1});
    let collision = json!({ "first_operation": 1, "second_operation": 3,
        "residue": [1,0,0], "denominator": 2 });
    let canonical = json!({"products": 12, "pair_tests": 13});
    let checks = json!({ "status": "checks", "canonical_work": canonical,
        "checks": [
            { "status": "validated", "donor": donor, "fitted_source_hash": "donor",
              "supplied_primitive_hash": "primitive", "origin": [0.25,0.0,0.0],
              "diagnostics": physical() }
        ] });
    let geometry = json!({ "crystal_hash": "primitive",
        "vectors_bohr": [[1.0,0.0,0.0],[0.0,2.0,0.0],[0.0,0.0,2.0]],
        "periodic": [true,true,true], "sites": [{"z": 2, "fractional": [0.0,0.0,0.0]}] });
    let mut source = geometry.clone();
    source["crystal_hash"] = json!("donor");
    source["vectors_bohr"][0][0] = json!(2.0);
    source["sites"]
        .as_array_mut()
        .unwrap()
        .push(json!({"z":2,"fractional":[0.5,0.0,0.0]}));
    json!({
        "schema": SCHEMA, "method": "native-automatic-symmetry-orchestration/1",
        "source_crystal_hash": "original",
        "settings": super::super::tests::fixture()["policy"],
        "frames": [
            { "index": 0, "outcome": { "status": "groups", "basis": basis(), "groups": [
                { "index": 0, "fit": { "status": "fitted", "fitted_source_hash": "donor",
                    "supplied_primitive_hash": "primitive", "diagnostics": { "iterations": 7, "physical": physical() } },
                  "canonical_work": canonical, "constraint_work": {"rows": 14,"reductions":15},
                  "cross_validation": { "status": "checks", "canonical_work": canonical,
                    "checks": [{"status":"not_validated","donor":donor,"products":16}] } },
                { "index": 1, "fit": {"status":"unresolved","iterations":8,"products":17},
                  "canonical_work": canonical, "constraint_work": {"rows":18,"reductions":19},
                  "cross_validation": checks },
                { "index": 2, "fit": {"status":"rejected","collision":collision},
                  "canonical_work": null, "constraint_work": null,
                  "cross_validation": {"status":"rejected","collision":collision} }
            ] } },
            { "index": 1, "outcome": { "status": "rejected", "reason": {
                "reason": "site_count", "site_count": 2, "translation_order": 3 } } },
            { "index": 2, "outcome": { "status": "rejected", "reason": {
                "reason": "duplicate_translation", "first_operation": 0,
                "second_operation": 2, "residue": [0,0,0], "denominator": 2 } } }
        ],
        "donors": [donor],
        "candidates": [
            {"index":donor,"witnessed":false,"dominated_by":target},
            {"index":target,"witnessed":true,"dominated_by":null}
        ],
        "frontier": [1],
        "relations": [
            {"source_candidate":0,"target_candidate":0,"group_index":null,
             "outcome":{"status":"lattice_not_included"},"work":containment_work(20)},
            {"source_candidate":0,"target_candidate":1,"group_index":null,
             "outcome":{"status":"rotation_not_included"},"work":containment_work(26)},
            {"source_candidate":1,"target_candidate":0,"group_index":null,
             "outcome":{"status":"origin_search","included_at":null,"constraint_rank":2,"candidates":32,"pair_tests":33},
             "work":containment_work(34)},
            {"source_candidate":1,"target_candidate":1,"group_index":1,
             "outcome":{"status":"origin_search","included_at":{
                "numerators":["9007199254740993","18446744073709551616","0"],
                "denominator":i128::MAX.to_string()},"constraint_rank":3,"candidates":40,"pair_tests":41},
             "work":containment_work(42)}
        ],
        "decision": {"status":"selected","witness":{
            "target":target,"donor":donor,"fitted_source":source,"supplied_primitive":geometry,
            "fractional_corrections":[[0.001,0.0,0.0],[-0.001,0.0,0.0]],
            "frame":{"basis":basis(),"representatives":[0],"mapping":[0,0],"images":[[0,0,0],[1,0,0]]},
            "operations":[{"rotation":[[1,0,0],[0,1,0],[0,0,1]],"translation":[0.0,0.0,0.0]}],
            "operation_basis":"selected_supplied_primitive","operation_geometry_hash":"primitive",
            "origin":[0.25,0.0,0.0],"diagnostics":physical()
        }},
        "work": { "translations":action_work(48), "frame_products":55, "searches":action_work(56),
            "fitting":{"products":63,"classification_products":64,"canonical_products":65,
                "fitting_products":66,"pair_tests":67,"rows":68,"reductions":69,"iterations":70},
            "cross_validation":{"checks":71,"products":72,"canonical_products":73,"validation_products":74,"pair_tests":75},
            "selection":{"products":76,"pair_tests":77,"comparisons":78,"containment":containment_work(79)} },
        "counts":{"translation_actions":85,"translation_groups":86,"primitive_actions":87,"primitive_groups":88}
    })
}

#[test]
fn complete_report_round_trips_json_toml_and_canonical_hash_with_wide_exact_origins() {
    let value = fixture();
    let report: Report = serde_json::from_value(value.clone()).unwrap();
    assert_eq!(serde_json::to_value(&report).unwrap(), value);
    let text = serde_json::to_string(&report).unwrap();
    assert_eq!(serde_json::from_str::<Report>(&text).unwrap(), report);
    let text = toml::to_string(&report).unwrap();
    let recovered: Report = toml::from_str(&text).unwrap();
    assert_eq!(recovered, report);
    let hash = content_hash(&report, SCHEMA).unwrap();
    assert_eq!(content_hash(&recovered, SCHEMA).unwrap(), hash);
    let mut changed = value;
    changed["relations"][3]["outcome"]["included_at"]["numerators"][0] = json!("9007199254740992");
    let changed: Report = serde_json::from_value(changed).unwrap();
    assert_ne!(content_hash(&changed, SCHEMA).unwrap(), hash);
    assert_ne!(
        content_hash(&report, "automatic-symmetry/0.2").unwrap(),
        hash
    );
    let mut changed_method = report;
    changed_method.method = "native-automatic-symmetry-orchestration/next".into();
    assert_ne!(content_hash(&changed_method, SCHEMA).unwrap(), hash);
}

fn add_fields(value: &mut Value) -> usize {
    match value {
        Value::Object(object) => {
            let count = object.values_mut().map(add_fields).sum::<usize>();
            object.insert("future_additive_field".into(), json!({"value":123}));
            count + 1
        }
        Value::Array(array) => array.iter_mut().map(add_fields).sum(),
        _ => 0,
    }
}

#[test]
fn every_report_record_accepts_additive_fields_without_changing_known_history() {
    let value = fixture();
    let expected: Report = serde_json::from_value(value.clone()).unwrap();
    let mut extra = value;
    assert!(add_fields(&mut extra) > 60);
    assert_eq!(
        serde_json::from_value::<Report>(extra.clone()).unwrap(),
        expected
    );
    assert_eq!(
        serde_json::from_str::<Report>(&extra.to_string()).unwrap(),
        expected
    );
    // TOML has no null: start from its typed optional-field encoding, then add
    // fields to every object in that encoding too.
    let mut extra = serde_json::to_value(toml::Value::try_from(&expected).unwrap()).unwrap();
    assert!(add_fields(&mut extra) > 60);
    let text = toml::to_string(&extra).unwrap();
    assert_eq!(toml::from_str::<Report>(&text).unwrap(), expected);
}

#[test]
fn unselected_decisions_never_require_or_serialize_a_geometry_fallback() {
    for decision in [
        Decision::NoCandidates,
        Decision::Unresolved,
        Decision::AmbiguousGroups,
        Decision::AmbiguousWitnesses,
    ] {
        let mut report: Report = serde_json::from_value(fixture()).unwrap();
        report.decision = decision;
        let value = serde_json::to_value(&report).unwrap();
        assert_eq!(value["decision"].as_object().unwrap().len(), 1);
        assert!(value["decision"].get("witness").is_none());
        assert_eq!(
            serde_json::from_value::<Report>(value.clone()).unwrap(),
            report
        );
        let text = toml::to_string(&report).unwrap();
        assert_eq!(toml::from_str::<Report>(&text).unwrap(), report);
        let mut extra = value;
        add_fields(&mut extra);
        assert_eq!(serde_json::from_value::<Report>(extra).unwrap(), report);
    }
}

// Wire shape only: the fixture is hand-written, so this pins how a recovered
// target's record decodes (an unresolved fit beside a validated donor check,
// and the supplied-primitive basis tag), not that a search produces one.
#[test]
fn recovered_target_record_decodes_its_exhaustion_and_supplied_basis() {
    let report: Report = serde_json::from_value(fixture()).unwrap();
    let FrameOutcome::Groups { basis, groups } = &report.frames[0].outcome else {
        panic!("accepted frame");
    };
    assert!(matches!(
        groups[1].fit,
        FitOutcome::Unresolved {
            iterations: 8,
            products: 17
        }
    ));
    let CrossEvidence::Checks { checks, .. } = &groups[1].cross_validation else {
        panic!("faithful target");
    };
    assert!(matches!(checks[0], Check::Validated { .. }));
    let Decision::Selected { witness } = &report.decision else {
        panic!("selected witness");
    };
    assert_eq!(witness.target.group, 1);
    assert_eq!(witness.donor.group, 0);
    assert_eq!(witness.frame.basis, *basis);
    assert_eq!(
        witness.operation_basis,
        OperationBasis::SelectedSuppliedPrimitive
    );
    assert_eq!(
        witness.operation_geometry_hash,
        witness.supplied_primitive.crystal_hash
    );
    assert_ne!(
        witness.operation_geometry_hash,
        witness.fitted_source.crystal_hash
    );
    assert_ne!(witness.operation_geometry_hash, report.source_crystal_hash);
    assert_eq!(
        witness.fractional_corrections.len(),
        witness.fitted_source.sites.len()
    );
    assert_eq!(
        witness.frame.mapping.len(),
        witness.fitted_source.sites.len()
    );
    assert_eq!(
        witness.frame.images.len(),
        witness.fitted_source.sites.len()
    );
    let relation = &report.relations[3];
    let candidate = report.candidates[usize::try_from(relation.source_candidate).unwrap()];
    let frame = &report.frames[usize::try_from(candidate.index.frame).unwrap()];
    assert_eq!(frame.index, 0);
    assert!(matches!(
        relation.outcome,
        ContainmentOutcome::OriginSearch {
            included_at: Some(_),
            ..
        }
    ));
}

#[test]
fn empty_evidence_and_exact_rejection_remain_distinct_and_unknown_states_fail() {
    let value = json!({"status":"checks","canonical_work":null,"checks":[]});
    let evidence: CrossEvidence = serde_json::from_value(value.clone()).unwrap();
    assert!(
        matches!(evidence, CrossEvidence::Checks {canonical_work:None,ref checks} if checks.is_empty())
    );
    assert_eq!(serde_json::to_value(&evidence).unwrap(), value);
    assert!(serde_json::from_value::<Decision>(json!({"status":"infeasible"})).is_err());
    assert!(serde_json::from_value::<Decision>(json!({"status":"selected"})).is_err());
    assert!(
        serde_json::from_value::<FitOutcome>(json!({"status":"unresolved","products":3})).is_err()
    );
    assert!(serde_json::from_value::<CrossEvidence>(json!({"status":"rejected"})).is_err());
    assert!(serde_json::from_value::<OperationBasis>(json!("original_ewald")).is_err());
}

#[test]
fn wire_indices_counters_and_signed_frame_entries_keep_their_declared_integer_domains() {
    let index = Index {
        frame: u64::MAX,
        group: (1_u64 << 53) + 1,
    };
    let value = serde_json::to_value(index).unwrap();
    assert_eq!(value["frame"].as_u64(), Some(u64::MAX));
    assert_eq!(value["group"].as_u64(), Some((1_u64 << 53) + 1));
    assert_eq!(serde_json::from_value::<Index>(value).unwrap(), index);
    assert!(serde_json::from_value::<Index>(json!({"frame":-1,"group":0})).is_err());
    assert!(serde_json::from_value::<Index>(json!({"frame":0.5,"group":0})).is_err());
    let work = CanonicalWork {
        products: u64::MAX,
        pair_tests: u64::MAX - 1,
    };
    assert_eq!(
        serde_json::from_str::<CanonicalWork>(&serde_json::to_string(&work).unwrap()).unwrap(),
        work
    );
    let basis = FrameBasis {
        numerator: [[i64::MIN, i64::MAX, 0]; 3],
        multiplicity: u32::MAX,
        coordinate_transform: [[i64::MAX, i64::MIN, -1]; 3],
    };
    let text = toml::to_string(&basis).unwrap();
    assert_eq!(toml::from_str::<FrameBasis>(&text).unwrap(), basis);
    let text = serde_json::to_string(&basis).unwrap();
    assert_eq!(serde_json::from_str::<FrameBasis>(&text).unwrap(), basis);
    let mut too_wide = serde_json::to_value(basis).unwrap();
    too_wide["multiplicity"] = json!(u64::from(u32::MAX) + 1);
    assert!(serde_json::from_value::<FrameBasis>(too_wide).is_err());
}
