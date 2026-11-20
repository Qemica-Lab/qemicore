//! Standalone ordinary-family JSON/TOML execution, native replay and audit.
use super::*;

fn directory() -> std::path::PathBuf {
    // Tests in this binary run in parallel and the clock is coarser than its
    // unit, so the time alone does not make a name unique; the counter does.
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let root = std::env::temp_dir().join(format!(
        "qemicore-family-cli-{}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    fs::create_dir(&root).unwrap();
    root
}

fn cleanup(root: &Path) {
    for entry in fs::read_dir(root).unwrap() {
        fs::remove_file(entry.unwrap().path()).unwrap();
    }
    fs::remove_dir(root).unwrap();
}

#[test]
fn json_toml_families_use_native_reports_threads_cache_and_audit() {
    for objective in ["factors", "integrals"] {
        let root = directory();
        let input = JobSpec::from_toml(include_str!(
            "../../../../doc/examples/shared-interaction-family.toml"
        ))
        .unwrap();
        let mut wire = serde_json::to_value(input).unwrap();
        wire["engine"]["interaction"]["family"]["thc"]["objective"] = json!(objective);
        let input: JobSpec = serde_json::from_value(wire.clone()).unwrap();
        fs::write(root.join("request.json"), wire.to_string()).unwrap();
        fs::write(root.join("request.toml"), input.to_toml().unwrap()).unwrap();
        fresh_threads(&root);
        let result = result(&root);
        let family = &result["factorization"]["interaction"]["family"];
        assert_eq!(family["candidates"].as_array().unwrap().len(), 3);
        assert_eq!(family["outcome"], "met");
        assert!(family["selected_encoding"].is_number());
        assert!(
            fs::read_to_string(root.join("report.md"))
                .unwrap()
                .contains("Automatic interaction-family selection")
        );
        cache_and_audit(&root);
        cleanup(&root);
    }
}

#[test]
fn invalid_family_requests_produce_structured_failures_without_partial_selection() {
    let root = directory();
    let input = JobSpec::from_toml(include_str!(
        "../../../../doc/examples/shared-interaction-family.toml"
    ))
    .unwrap();
    for case in 0..2 {
        let mut wire = serde_json::to_value(&input).unwrap();
        if case == 0 {
            wire["task"]["prop"] = json!("energy");
        } else {
            wire["engine"]["interaction"]["family"]["candidates"][1]["rank"] = json!(1);
        }
        fs::write(root.join("request.json"), wire.to_string()).unwrap();
        let completed = command(&root, "2")
            .args([
                "run",
                "--request",
                "request.json",
                "--output",
                "result.json",
            ])
            .output()
            .unwrap();
        assert!(!completed.status.success());
        let failed = result(&root);
        assert_eq!(failed["status"], "fail");
        assert!(failed["error"].is_object());
        assert!(failed["factorization"].is_null());
        assert!(failed["resource"].is_null());
    }
    cleanup(&root);
}
