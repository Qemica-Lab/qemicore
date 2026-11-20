//! `qemicore capabilities`: the engine described as data.
//!
//! An agent framework must be able to learn what this build computes without
//! consuming human-readable text, and it must never learn it from a document
//! older than the engine. So the document is assembled at run time from the
//! tables the engine dispatches on, and these tests hold it to them.

use std::path::PathBuf;
use std::process::Command;

use qemicore::workflow;

fn binary() -> Option<PathBuf> {
    let mut dir = std::env::current_exe().ok()?;
    dir.pop();
    dir.pop();
    let path = dir.join(format!("qemicore{}", std::env::consts::EXE_SUFFIX));
    path.is_file().then_some(path)
}

/// **The CLI serves the library's document, byte for byte across calls**,
/// with and without the `--json` spelling, and refuses anything else by
/// field.
#[test]
fn the_cli_serves_the_document() {
    let Some(bin) = binary() else { return };
    let library = workflow::capabilities_document().expect("document");
    let mut outputs = Vec::new();
    for args in [vec!["capabilities"], vec!["capabilities", "--json"]] {
        let out = Command::new(&bin).args(&args).output().expect("spawn");
        assert!(
            out.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let parsed: serde_json::Value =
            serde_json::from_slice(&out.stdout).expect("the output is JSON");
        assert_eq!(
            parsed, library,
            "{args:?} differs from the library document"
        );
        outputs.push(out.stdout);
    }
    assert_eq!(outputs[0], outputs[1]);

    let out = Command::new(&bin)
        .args(["capabilities", "--verbose"])
        .output()
        .expect("spawn");
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("argv"),
        "the refusal names the field"
    );
}

/// **Nothing in the document is typed twice.** Every property the executor
/// accepts, every vendored basis, every published code, and every method
/// card is in it — and a method's parameters carry the defaults the cards
/// bind to code literals.
#[test]
fn the_document_agrees_with_the_engine_tables() {
    let document = workflow::capabilities_document().expect("document");

    let properties: Vec<&str> = document["properties"]
        .as_array()
        .expect("array")
        .iter()
        .map(|v| v.as_str().expect("str"))
        .collect();
    assert_eq!(properties, workflow::PROPERTIES);
    // Every listed property runs, or at least is dispatched rather than
    // refused as unknown: the refusal for an unknown one names the list.
    let spec = qemicore::common::schema::job::JobSpec::from_json(
        r#"{"mol":{"geom":"1\nH\nH 0 0 0\n","charge":0,"mult":2},"task":{"prop":"no-such-property"},"method":{"method":"UHF","basis":"STO-3G"}}"#,
    )
    .expect("spec");
    // The refusal comes back as a failed result carrying the error, which is
    // the engine contract: a result file is always written.
    let result = workflow::execute(&qemicore::common::ctx::Ctx::new(), &spec).expect("a result");
    match result.error {
        Some(qemicore::common::QError::Unsupported { hint, .. }) => {
            let hint = hint.unwrap_or_default();
            for property in workflow::PROPERTIES {
                assert!(
                    hint.contains(&format!("{property:?}")),
                    "{property} missing from the hint"
                );
            }
        }
        other => panic!("expected an Unsupported refusal, got {other:?}"),
    }

    let bases: Vec<&str> = document["basis_sets"]
        .as_array()
        .expect("array")
        .iter()
        .map(|v| v.as_str().expect("str"))
        .collect();
    assert_eq!(bases, qemicore::basis::library::available_bases());

    let codes: Vec<&str> = document["error_codes"]["codes"]
        .as_array()
        .expect("array")
        .iter()
        .map(|c| c["code"].as_str().expect("str"))
        .collect();
    for entry in workflow::code_catalogue_document().codes {
        assert!(
            codes.contains(&entry.code.as_str()),
            "{} missing",
            entry.code
        );
    }

    let methods = document["methods"].as_array().expect("array");
    let names: Vec<&str> = methods
        .iter()
        .map(|m| m["name"].as_str().expect("str"))
        .collect();
    for wanted in ["RHF", "MP2"] {
        assert!(
            names.iter().any(|n| n.contains(wanted)),
            "no method named like {wanted} in {names:?}"
        );
    }
    let mp2 = methods
        .iter()
        .find(|m| m["module"].as_str().is_some_and(|s| s.contains("mp2")))
        .expect("the MP2 card");
    let frozen = mp2["parameters"]
        .as_array()
        .expect("array")
        .iter()
        .find(|p| p["name"] == "frozen_core")
        .expect("frozen_core parameter");
    assert_eq!(frozen["default"], "None");
    assert!(
        mp2["budget_terms"]
            .as_array()
            .expect("array")
            .iter()
            .any(|t| t == "method")
    );
    assert!(mp2["citations"].as_array().expect("array").len() >= 2);
}

/// **The geometry screen is advertised as what it is.** Its rule, radius
/// table and ranges come from the constants and the vendored envelopes the
/// screen itself reads, and the document says in so many fields that passing
/// it validates nothing: no status is raised, no width moves, no coverage is
/// certified, and the classifier the estimators lack is still lacking.
#[test]
fn the_geometry_screen_is_advertised_as_a_necessary_condition() {
    use qemicore::workflow::contract::envelope;
    let document = workflow::capabilities_document().expect("document");
    let estimators = &document["error_estimators"];
    assert_eq!(estimators["automatic_system_classifier"], false);
    assert_eq!(estimators["job_coverage_certified"], false);
    let screen = &estimators["geometry_envelope_screen"];
    assert_eq!(screen["rule"], envelope::RULE);
    assert_eq!(screen["radii"], envelope::RADII);
    assert_eq!(screen["artifact"], envelope::FILE);
    assert_eq!(screen["max_atoms"], envelope::MAX_ATOMS);
    for claim in [
        "raises_status",
        "changes_widths",
        "validates_geometry",
        "single_reference_diagnostic",
        "job_coverage_certified",
        "contract_screens_final_structure",
    ] {
        assert_eq!(screen[claim], false, "{claim}");
    }
    // A contract screens the geometry it was given, and the document says
    // which structure that is for a job that moves the atoms.
    assert!(
        screen["applies_to"][envelope::W4_11]
            .as_str()
            .expect("text")
            .contains("starting structure, not the one the energy is reported at")
    );
    // MP2's term is screened where the full-CI statistic is transferred and
    // nowhere else, and the route that carries no such term is named.
    let full_ci = screen["applies_to"][envelope::FULL_CI]
        .as_str()
        .expect("text");
    for part in [
        "wherever the full-CI statistic is transferred",
        "engine.interaction carries no full-CI term and is not screened",
    ] {
        assert!(full_ci.contains(part), "{part}: {full_ci}");
    }
    assert!(
        screen["inside"]
            .as_str()
            .expect("text")
            .contains("never raised")
    );
    assert!(
        screen["outside"]
            .as_str()
            .expect("text")
            .starts_with("out_of_domain")
    );
    assert!(
        screen["inside"]
            .as_str()
            .expect("text")
            .contains("necessary condition")
    );
    let populations = screen["populations"].as_object().expect("populations");
    assert_eq!(populations.len(), 2);
    for name in [envelope::W4_11, envelope::FULL_CI] {
        let vendored = envelope::population(name).expect("vendored envelope");
        let listed = &populations[name];
        assert_eq!(listed["molecules"], vendored.molecules);
        assert_eq!(
            listed["ratio_min"].as_f64().expect("number").to_bits(),
            vendored.ratio_min.to_bits()
        );
        assert_eq!(
            listed["ratio_max"].as_f64().expect("number").to_bits(),
            vendored.ratio_max.to_bits()
        );
        assert!(screen["applies_to"][name].is_string(), "{name}");
    }
    let policy = document["calibration"]["policy"].as_str().expect("policy");
    assert!(policy.contains("not certified job coverage"), "{policy}");
}

/// **The spin-class models are advertised as what they are.** The figures are
/// the ones a contract is selected on, the class is said to come from the
/// multiplicity alone, and the document says in so many fields that a label
/// classifies no chemistry, raises no status and certifies no coverage.
#[test]
fn the_spin_class_models_are_advertised_with_their_limits() {
    use qemicore::common::units::Energy;
    use qemicore::workflow::contract::classes::{ATOMIZATION, FILE, HYDROGENATION};
    use qemicore::workflow::contract::{SpinClass, effective_error_for, reference_rung};
    let document = workflow::capabilities_document().expect("document");
    let estimators = &document["error_estimators"];
    // Deciding a class from the multiplicity is not a system classifier.
    assert_eq!(estimators["automatic_system_classifier"], false);
    assert_eq!(estimators["job_coverage_certified"], false);
    let models = &estimators["spin_class_models"];
    assert_eq!(models["artifact"], FILE);
    assert_eq!(models["artifact_schema"], "class-calibration/1");
    assert_eq!(models["rule"], "substrate-multiplicity/1");
    assert_eq!(models["estimator"], "native-group-split-conformal/1");
    for claim in [
        "chemical_classifier",
        "single_reference_diagnostic",
        "raises_status",
        "job_coverage_certified",
    ] {
        assert_eq!(models[claim], false, "{claim}");
    }
    for (field, part) in [
        ("class_decided_from", "mol.mult alone"),
        ("applies_to", "a pinned job carries no contract term"),
        ("lower_rungs", "same-sample"),
        ("lower_rungs", "out_of_domain for an open-shell job"),
        ("unsupported_class", "the pooled model with the reason"),
        ("validation_counts_are", "not coverage of a job"),
    ] {
        let text = models[field].as_str().expect("text");
        assert!(text.contains(part), "{field}: {text}");
    }
    // The advertised widths are the ones selection uses, class by class.
    let composed = &models["composed_quantity"][HYDROGENATION];
    for (key, class) in [
        ("closed_shell", Some(SpinClass::ClosedShell)),
        ("open_shell", Some(SpinClass::OpenShell)),
        ("pooled", None),
    ] {
        let entry = &composed[key];
        assert!(entry["fallback"].is_null(), "{key}");
        let width = entry["minus_kcal_mol"]
            .as_f64()
            .expect("number")
            .max(entry["plus_kcal_mol"].as_f64().expect("number"));
        let selected =
            Energy::hartree(effective_error_for(reference_rung(), class)).as_kcal_per_mol();
        assert!((width - selected).abs() < 1e-9, "{key}: {width} {selected}");
        let parts = ["training", "calibration", "validation"]
            .map(|part| entry[part].as_u64().expect("count"));
        assert_eq!(
            parts.iter().sum::<u64>(),
            entry["members"].as_u64().expect("count")
        );
        assert!(
            entry["validation_inside"].as_u64().expect("count") <= parts[2],
            "{key}"
        );
    }
    assert_eq!(composed["closed_shell"]["members"], 91);
    assert_eq!(composed["open_shell"]["members"], 35);
    assert_eq!(composed["pooled"]["members"], 126);
    // The atomization figure is beside the composed one and is not called a
    // worst case: for open-shell substrates it is the narrower of the two.
    assert!(models.get("worst_case_quantity").is_none());
    let beside = &models["also_reported_quantity"][ATOMIZATION];
    assert_eq!(beside["closed_shell"]["members"], 105);
    assert_eq!(beside["open_shell"]["members"], 35);
    assert_eq!(beside["pooled"]["members"], 140);
    let width = |entry: &serde_json::Value| {
        entry["minus_kcal_mol"]
            .as_f64()
            .expect("number")
            .max(entry["plus_kcal_mol"].as_f64().expect("number"))
    };
    for (key, atomization_is_wider) in [
        ("closed_shell", true),
        ("pooled", true),
        ("open_shell", false),
    ] {
        assert_eq!(
            width(&beside[key]) > width(&composed[key]),
            atomization_is_wider,
            "{key}"
        );
    }
    for (field, part) in [
        ("also_reported_quantity_is", "not a worst case"),
        ("labels_held_to_the_set_by", "not by this reader"),
    ] {
        let text = models[field].as_str().expect("text");
        assert!(text.contains(part), "{field}: {text}");
    }
    let policy = document["calibration"]["policy"].as_str().expect("policy");
    assert!(
        policy.contains("error_estimators.spin_class_models"),
        "{policy}"
    );
}
