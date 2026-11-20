//! Full-integral THC jobs run standalone, including canonical TOML and cache audit.
use qemicore::common::schema::result::CalcResult;
use std::{fs, process::Command};

#[test]
fn standalone_full_integral_thc_json_toml_and_audited_threads_agree() {
    let root =
        std::env::temp_dir().join(format!("qemicore-thc-integrals-cli-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let input = root.join("request.json");
    let output = root.join("result.json");
    let report = root.join("report.md");
    let store = root.join("cache.qdb");
    fs::write(&input,r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"fock":"direct","cholesky_threshold":0.01,"stability":{"mode":"off"}},"task":{"prop":"resource","precision":0.001,"encoding":{"thc":{"rank":3,"objective":"integrals"}}}}"#).unwrap();
    let run = |request: &std::path::Path, threads: &str| {
        let done = Command::new(env!("CARGO_BIN_EXE_qemicore"))
            .current_dir(&root)
            .env_clear()
            .env("PATH", "")
            .env("RAYON_NUM_THREADS", threads)
            .args(["run", "--request"])
            .arg(request)
            .arg("--output")
            .arg(&output)
            .arg("--report")
            .arg(&report)
            .arg("--store")
            .arg(&store)
            .arg("--verify-cache")
            .output()
            .unwrap();
        assert!(done.status.success(), "{done:?}");
        CalcResult::from_json(&fs::read_to_string(&output).unwrap()).unwrap()
    };
    let first = run(&input, "1");
    let fit = first.resource.as_ref().unwrap().encodings[2]
        .thc_fit
        .as_ref()
        .unwrap();
    assert_eq!(fit.method, "native-full-integral-variable-projection/1");
    assert!(fit.relative_residual < 1e-8);
    assert!(fit.factor_relative_residual.is_some());
    let coefficients = first.resource.as_ref().unwrap().encodings[2]
        .thc_coefficient_precision
        .as_ref()
        .unwrap();
    assert_eq!(coefficients.method, "native-thc-triangular-alias/1");
    assert_eq!(coefficients.coefficient_bits, 10);
    assert!(coefficients.denominator.parse::<u128>().unwrap() > 0);
    for threads in ["2", "8"] {
        let result = run(&input, threads);
        assert_eq!(result.resource, first.resource);
        assert_eq!(
            serde_json::to_value(result.cache_audit).unwrap()["outcome"],
            "matched"
        );
    }
    let toml = root.join("request.toml");
    fs::write(&toml,"[mol]\ngeom = \"H 0 0 0\\nH 0 0 0.74\"\n[method]\nmethod = \"RHF\"\nbasis = \"STO-3G\"\n[engine]\nfock = \"direct\"\ncholesky_threshold = 0.01\n[engine.stability]\nmode = \"off\"\n[task]\nprop = \"resource\"\nprecision = 0.001\n[task.encoding.thc]\nrank = 3\nobjective = \"integrals\"\n").unwrap();
    assert_eq!(run(&toml, "2").resource, first.resource);
    assert!(
        fs::read_to_string(&report)
            .unwrap()
            .contains("Relative integral residual")
    );
    assert!(
        fs::read_to_string(&report)
            .unwrap()
            .contains("tensor-hypercontraction coefficient precision")
    );
    let mut fine: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&input).unwrap()).unwrap();
    fine["task"]["encoding"]["coefficient_bits"] = serde_json::json!(64);
    fine["task"]["encoding"]["rotation_bits"] = serde_json::json!(64);
    fine["task"]["encoding"]["thc_rotation_precision"] = serde_json::json!(true);
    fs::write(&input, fine.to_string()).unwrap();
    let fine = run(&input, "2");
    rotation_checks(&fine, &first, &report);
    for threads in ["1", "8"] {
        let audited = run(&input, threads);
        assert_eq!(audited.resource, fine.resource);
        assert_eq!(
            serde_json::to_value(audited.cache_audit).unwrap()["outcome"],
            "matched"
        );
    }
    let mut document = fs::read_to_string(&toml).unwrap();
    document.push_str("\n[task.encoding]\ncoefficient_bits = 64\nrotation_bits = 64\nthc_rotation_precision = true\n");
    fs::write(&toml, document).unwrap();
    assert_eq!(run(&toml, "2").resource, fine.resource);
    preparation_checks(&input, &toml, &report, &fine, run);
    for file in [&input, &output, &report, &store, &toml] {
        fs::remove_file(file).unwrap();
    }
    fs::remove_dir(root).unwrap();
}

fn preparation_checks(
    input: &std::path::Path,
    toml: &std::path::Path,
    report: &std::path::Path,
    fine: &CalcResult,
    run: impl Fn(&std::path::Path, &str) -> CalcResult,
) {
    let mut prepared: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(input).unwrap()).unwrap();
    prepared["task"]["encoding"]["thc_preparation_bits"] = serde_json::json!(64);
    prepared["task"]["encoding"]
        .as_object_mut()
        .unwrap()
        .remove("thc_rotation_precision");
    fs::write(input, prepared.to_string()).unwrap();
    let prepared = run(input, "1");
    assert_eq!(prepared.energy, fine.energy);
    let p = prepared.resource.as_ref().unwrap().encodings[2]
        .thc_preparation
        .as_ref()
        .unwrap();
    assert_eq!(p.register.angle_bits, 64);
    assert!(p.combined_bound < 1e-10);
    assert!(
        fs::read_to_string(report)
            .unwrap()
            .contains("tensor-hypercontraction flagged preparation")
    );
    for threads in ["2", "8"] {
        let audited = run(input, threads);
        assert_eq!(audited.resource, prepared.resource);
        assert_eq!(
            serde_json::to_value(audited.cache_audit).unwrap()["outcome"],
            "matched"
        );
    }
    let document = fs::read_to_string(toml)
        .unwrap()
        .replace("thc_rotation_precision = true", "thc_preparation_bits = 64");
    fs::write(toml, document).unwrap();
    assert_eq!(run(toml, "2").resource, prepared.resource);
}

fn rotation_checks(fine: &CalcResult, first: &CalcResult, report: &std::path::Path) {
    assert_eq!(fine.energy, first.energy);
    let p = fine.resource.as_ref().unwrap().encodings[2]
        .thc_coefficient_precision
        .as_ref()
        .unwrap();
    assert!(p.bound < 1e-10);
    assert!(p.denominator.parse::<u128>().unwrap() > u128::from(u64::MAX));
    let rotations = fine.resource.as_ref().unwrap().encodings[2]
        .thc_rotation_precision
        .as_ref()
        .unwrap();
    assert_eq!(rotations.rotation_bits, 64);
    assert!(rotations.combined_bound < 1e-10);
    assert_eq!(rotations.coefficient_bound.to_bits(), p.bound.to_bits());
    assert!(
        fs::read_to_string(report)
            .unwrap()
            .contains("tensor-hypercontraction orbital rotation precision")
    );
}
