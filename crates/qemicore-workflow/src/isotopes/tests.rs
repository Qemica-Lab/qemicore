use super::*;
use serde_json::json;

fn job() -> JobSpec {
    JobSpec::from_json(
        &json!({
            "mol":{"geom":"H 0 0 0\nH 0 0 0.74"},
            "method":{"method":"RHF","basis":"STO-3G"}, "task":{"prop":"frequencies"},
            "engine":{"thermo":{"isotopes":{"labels":["H-2","H-1"]}}}
        })
        .to_string(),
    )
    .unwrap()
}

#[test]
fn source_metadata_agrees_with_the_bundled_manifest_and_scope() {
    let manifest: serde_json::Value = serde_json::from_str(isotope::MANIFEST).unwrap();
    assert_eq!(manifest["sha256"], DATA_SHA256);
    assert_eq!(manifest["dataset"], isotope::DATASET);
    assert_eq!(manifest["license"], "CC-BY-3.0");
    let ctx = Ctx::new();
    let report = build(&ctx, &job()).unwrap().unwrap();
    assert_eq!(report.value.atoms[0].source_table, "A");
    assert_eq!(report.value.atoms[0].source_page, "030003-2");
    assert!(report.value.uncertainty_note.contains("not propagated"));
    let caps = crate::capabilities_document().unwrap();
    // Published bounded scope was verified on 2026-09-25; this source check
    // must agree with the capability-registry test, not the earlier draft flag.
    assert_eq!(caps["named_isotopes"]["verification_in_progress"], false);
    assert_eq!(caps["named_isotopes"]["external_resources_required"], false);
    assert_eq!(caps["named_isotopes"]["natural_abundances"], false);
}

#[test]
fn report_storage_is_retained_during_comparison_and_released_on_exit() {
    let bytes = workspace_bytes(2).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let report = build(&ctx, &job()).unwrap().unwrap();
    assert_eq!(ctx.memory().used(), bytes);
    assert!(same_report(&report.value, &report.value));
    assert!(matches!(
        build(&ctx, &job()),
        Err(QError::MemoryExceeded { .. })
    ));
    drop(report);
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert!(matches!(build(&ctx, &job()), Err(QError::Cancelled { .. })));
    assert_eq!(ctx.memory().used(), 0);
    assert!(workspace_bytes(usize::MAX).is_err());
}

#[test]
fn every_known_source_field_is_compared_and_unknown_result_fields_are_additive() {
    let ctx = Ctx::new();
    let original = build(&ctx, &job()).unwrap().unwrap();
    for pointer in [
        "/method",
        "/dataset",
        "/data_sha256",
        "/source_citation",
        "/source_url",
        "/license",
        "/license_url",
        "/adaptation",
        "/mass_convention",
        "/uncertainty_note",
        "/atoms/0/label",
        "/atoms/0/atomic_number",
        "/atoms/0/mass_number",
        "/atoms/0/mass_u",
        "/atoms/0/uncertainty_u",
        "/atoms/0/source_table",
        "/atoms/0/source_page",
    ] {
        let mut wire = serde_json::to_value(&original.value).unwrap();
        let target = wire.pointer_mut(pointer).unwrap();
        *target = if let Some(n) = target.as_u64() {
            json!(n + 1)
        } else if let Some(n) = target.as_f64() {
            json!(f64::from_bits(n.to_bits() + 1))
        } else {
            json!("altered")
        };
        let changed: IsotopeMassBlock = serde_json::from_value(wire).unwrap();
        assert!(!same_report(&original.value, &changed), "{pointer}");
    }
    let mut changed = original.value.clone();
    changed.atoms.pop();
    assert!(!same_report(&original.value, &changed));
    let mut wire = serde_json::to_value(&original.value).unwrap();
    wire["future_metadata"] = json!(true);
    wire["atoms"][0]["future_metadata"] = json!(true);
    let future: IsotopeMassBlock = serde_json::from_value(wire).unwrap();
    assert!(same_report(&original.value, &future));
}
