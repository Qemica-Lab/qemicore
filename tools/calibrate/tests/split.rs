//! Tool artifacts work outside the checkout with no executables on PATH.
use std::{
    collections::BTreeMap,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

use qemicore_common::ctx::Ctx;
use qemicore_uq::{
    Calibration, ErrorModel,
    calibration::{
        SCHEMA,
        split::{Artifact, PLAN_SCHEMA, Plan, Unit},
    },
    estimator::ResidualUnits,
};

static NEXT: AtomicU64 = AtomicU64::new(0);
struct Fixture {
    dir: PathBuf,
    executable: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "qemicore-split-cli-{}-{stamp}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).unwrap();
        let executable = dir.join("calibrate");
        let adjacent = std::env::current_exe()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("calibrate");
        // The normal Cargo deps layout and a copied deps/tool cohort both use
        // their adjacent tool. Only nonstandard harness layouts use Cargo's path.
        let source = if adjacent.is_file() {
            adjacent
        } else {
            PathBuf::from(env!("CARGO_BIN_EXE_calibrate"))
        };
        std::fs::copy(source, &executable).unwrap();
        let reactions: Vec<_> = (0..24).map(|i| format!("r{i:02}")).collect();
        let model = ErrorModel::fit(
            "HF",
            "test",
            "exact synthetic",
            "energy",
            (0..24).map(f64::from).collect(),
            0.75,
        )
        .unwrap();
        let source = Calibration {
            schema: SCHEMA.into(),
            engine: "native-test".into(),
            reference: "exact synthetic".into(),
            reference_note: "Not chemical coverage validation".into(),
            reactions: reactions.clone(),
            models: BTreeMap::from([("HF/test".into(), model)]),
        };
        let plan = Plan {
            schema: PLAN_SCHEMA.into(),
            dataset: "synthetic".into(),
            system_class: "synthetic".into(),
            units: ResidualUnits::Hartree,
            coverage: 0.75,
            training: reactions[..4].to_vec(),
            calibration: reactions[4..16].to_vec(),
            validation: reactions[16..].to_vec(),
            groups: reactions
                .into_iter()
                .map(|name| (name.clone(), name))
                .collect(),
            unit: Unit::Observation,
        };
        std::fs::write(dir.join("source.json"), source.to_json().unwrap()).unwrap();
        std::fs::write(
            dir.join("plan.json"),
            serde_json::to_string_pretty(&plan).unwrap(),
        )
        .unwrap();
        Self { dir, executable }
    }
    fn invoke(&self, args: &[&str], workers: usize) -> Output {
        Command::new(&self.executable)
            .current_dir(&self.dir)
            .env_clear()
            .env("PATH", "")
            .env("RAYON_NUM_THREADS", workers.to_string())
            .args(args)
            .output()
            .unwrap()
    }
    fn json(&self, path: &str) -> serde_json::Value {
        serde_json::from_slice(&std::fs::read(self.dir.join(path)).unwrap()).unwrap()
    }

    fn query_fixture(&self) {
        assert!(
            self.invoke(&["split", "source.json", "plan.json", "artifact.json"], 1)
                .status
                .success()
        );
        std::fs::write(
            self.dir.join("request.json"),
            serde_json::json!({
                "method": "hf", "basis": "test", "quantity": "energy",
                "system_class": "synthetic", "units": "hartree", "coverage": 0.75
            })
            .to_string(),
        )
        .unwrap();
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn native_measurements_are_standalone_replayable_and_byte_identical() {
    let fixture = Fixture::new();
    std::fs::write(
        fixture.dir.join("molecules.json"),
        include_str!("../../../tests/fixtures/native-split-measurement.json"),
    )
    .unwrap();
    let mut first = None;
    for workers in [1, 2, 8] {
        let output = format!("measured-{workers}.json");
        let result = fixture.invoke(&["measure-split", "molecules.json", &output], workers);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let bytes = std::fs::read(fixture.dir.join(&output)).unwrap();
        if let Some(first) = &first {
            assert_eq!(&bytes, first);
        } else {
            first = Some(bytes);
        }
        let bundle = fixture.json(&output);
        assert_eq!(bundle["coverage_verified"], false);
        assert_eq!(bundle["measurements"].as_array().unwrap().len(), 7);
        assert_eq!(bundle["artifact"]["models"].as_object().unwrap().len(), 3);
        let artifact = format!("native-artifact-{workers}.json");
        std::fs::write(fixture.dir.join(&artifact), bundle["artifact"].to_string()).unwrap();
        assert!(
            fixture
                .invoke(&["verify-split", &artifact], workers)
                .status
                .success()
        );
    }
    let before = std::fs::read(fixture.dir.join("molecules.json")).unwrap();
    assert!(
        !fixture
            .invoke(&["measure-split", "molecules.json", "molecules.json"], 1)
            .status
            .success()
    );
    assert_eq!(
        std::fs::read(fixture.dir.join("molecules.json")).unwrap(),
        before
    );
}

#[test]
fn native_measurement_refusals_do_not_publish_or_follow_output_symlinks() {
    let fixture = Fixture::new();
    let mut request: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/native-split-measurement.json"
    ))
    .unwrap();
    request["plan"]["groups"]["heh-1"] = "h2".into();
    std::fs::write(fixture.dir.join("bad.json"), request.to_string()).unwrap();
    for args in [
        vec!["measure-split"],
        vec!["measure-split", ".", "absent.json"],
        vec!["measure-split", "bad.json", "absent.json"],
    ] {
        assert!(!fixture.invoke(&args, 1).status.success());
        assert!(!fixture.dir.join("absent.json").exists());
    }
    #[cfg(unix)]
    {
        std::fs::write(
            fixture.dir.join("good.json"),
            include_str!("../../../tests/fixtures/native-split-measurement.json"),
        )
        .unwrap();
        std::os::unix::fs::symlink("absent.json", fixture.dir.join("alias.json")).unwrap();
        assert!(
            !fixture
                .invoke(&["measure-split", "good.json", "alias.json"], 1)
                .status
                .success()
        );
        assert!(!fixture.dir.join("absent.json").exists());
    }
}

#[test]
fn native_measurement_accepts_the_group_unit_and_refuses_an_unsupported_group_rank() {
    let fixture = Fixture::new();
    let mut request: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/native-split-measurement.json"
    ))
    .unwrap();
    // The three calibration observations share the declared group "heh": one
    // group score, so 0.5 is rank ceil(0.5 * 2) = 1 of 1 and 0.75 would be
    // rank 2 of 1. One by one the same three support 0.75 (rank 3 of 3).
    request["plan"]["unit"] = "group".into();
    std::fs::write(fixture.dir.join("group.json"), request.to_string()).unwrap();
    request["plan"]["coverage"] = 0.75.into();
    std::fs::write(fixture.dir.join("unsupported.json"), request.to_string()).unwrap();
    let refused = fixture.invoke(&["measure-split", "unsupported.json", "absent.json"], 1);
    assert!(!refused.status.success());
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(stderr.contains("groups cannot support"), "{stderr}");
    assert!(!fixture.dir.join("absent.json").exists());

    let result = fixture.invoke(&["measure-split", "group.json", "measured.json"], 1);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let bundle = fixture.json("measured.json");
    assert_eq!(bundle["coverage_verified"], false);
    assert_eq!(bundle["artifact"]["plan"]["unit"], "group");
    let measurements = bundle["measurements"].as_array().unwrap();
    assert_eq!(measurements.len(), 7);
    let models = bundle["artifact"]["models"].as_object().unwrap();
    assert_eq!(models.len(), 3);
    for (key, model) in models {
        // Recomputed from the residuals the bundle records, in request order:
        // h2-1, h2-2 (training), heh-1..3 (calibration), h3-1, h3-2 (validation).
        // Measurement records are keyed by method, models by method/basis.
        let method = key.strip_suffix("/STO-3G").unwrap();
        let residuals: Vec<f64> = measurements
            .iter()
            .map(|row| row["energies"][method]["residual"].as_f64().unwrap())
            .collect();
        let median = residuals[0].midpoint(residuals[1]);
        let score = |index: usize| (residuals[index] - median).abs();
        let half_width = score(2).max(score(3)).max(score(4));
        let worst = score(5).max(score(6));
        assert_eq!(model["implementation"], "native-group-split-conformal/1");
        assert_eq!(
            model["median"].as_f64().unwrap().to_bits(),
            median.to_bits()
        );
        assert_eq!(
            model["half_width"].as_f64().unwrap().to_bits(),
            half_width.to_bits()
        );
        let report = &model["groups"];
        assert_eq!(report["calibration_groups"], 1);
        let groups = report["validation"].as_array().unwrap();
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0]["group"], "h3");
        assert_eq!(groups[0]["members"], 2);
        assert_eq!(
            groups[0]["score"].as_f64().unwrap().to_bits(),
            worst.to_bits()
        );
        assert_eq!(groups[0]["covered"], worst <= half_width);
        assert_eq!(report["covered_count"], u64::from(worst <= half_width));
        assert_eq!(model["validation"].as_array().unwrap().len(), 2);
    }
    std::fs::write(
        fixture.dir.join("extracted.json"),
        bundle["artifact"].to_string(),
    )
    .unwrap();
    assert!(
        fixture
            .invoke(&["verify-split", "extracted.json"], 1)
            .status
            .success()
    );
}

#[test]
fn standalone_build_replay_and_worker_identity() {
    let fixture = Fixture::new();
    let mut first = None;
    for workers in [1, 2, 8] {
        let filename = format!("artifact-{workers}.json");
        let output = fixture.invoke(&["split", "source.json", "plan.json", &filename], workers);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let bytes = std::fs::read(fixture.dir.join(&filename)).unwrap();
        if let Some(first) = &first {
            assert_eq!(&bytes, first);
        } else {
            first = Some(bytes.clone());
        }
        let verified = fixture.invoke(&["verify-split", &filename], workers);
        assert!(
            verified.status.success(),
            "{}",
            String::from_utf8_lossy(&verified.stderr)
        );
        let artifact =
            Artifact::from_json(&Ctx::new(), std::str::from_utf8(&bytes).unwrap()).unwrap();
        assert_eq!(artifact.models()["HF/test"].covered_count, 0);
        assert_eq!(fixture.json(&filename)["coverage_verified"], false);
    }
}

#[test]
fn output_creation_never_overwrites_inputs_existing_artifacts_or_symlinks() {
    let fixture = Fixture::new();
    let original = std::fs::read(fixture.dir.join("source.json")).unwrap();
    let result = fixture.invoke(&["split", "source.json", "plan.json", "source.json"], 1);
    assert!(!result.status.success());
    assert_eq!(
        std::fs::read(fixture.dir.join("source.json")).unwrap(),
        original
    );
    assert!(
        fixture
            .invoke(&["split", "source.json", "plan.json", "artifact.json"], 1)
            .status
            .success()
    );
    let artifact = std::fs::read(fixture.dir.join("artifact.json")).unwrap();
    assert!(
        !fixture
            .invoke(&["split", "source.json", "plan.json", "artifact.json"], 1)
            .status
            .success()
    );
    assert_eq!(
        std::fs::read(fixture.dir.join("artifact.json")).unwrap(),
        artifact
    );
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("uncreated.json", fixture.dir.join("alias.json")).unwrap();
        assert!(
            !fixture
                .invoke(&["split", "source.json", "plan.json", "alias.json"], 1)
                .status
                .success()
        );
        assert!(!fixture.dir.join("uncreated.json").exists());
    }
}

#[test]
fn malformed_commands_sources_and_cross_split_groups_do_not_write_outputs() {
    let fixture = Fixture::new();
    for args in [
        vec!["split"],
        vec!["verify-split"],
        vec!["verify-split", "source.json", "extra"],
        vec![
            "split",
            "source.json",
            "plan.json",
            "artifact.json",
            "--coverage",
            "0.5",
        ],
    ] {
        assert!(!fixture.invoke(&args, 1).status.success());
    }
    assert!(!fixture.dir.join("artifact.json").exists());
    let mut plan = fixture.json("plan.json");
    assert!(
        !fixture
            .invoke(&["split", ".", "plan.json", "artifact.json"], 1)
            .status
            .success()
    );
    let oversized = std::fs::File::create(fixture.dir.join("oversized.json")).unwrap();
    oversized
        .set_len(qemicore_uq::calibration::split::MAX_JSON_BYTES as u64 + 1)
        .unwrap();
    assert!(
        !fixture
            .invoke(
                &["split", "oversized.json", "plan.json", "artifact.json"],
                1
            )
            .status
            .success()
    );
    plan["groups"]["r16"] = "r00".into();
    std::fs::write(fixture.dir.join("bad-plan.json"), plan.to_string()).unwrap();
    assert!(
        !fixture
            .invoke(
                &["split", "source.json", "bad-plan.json", "artifact.json"],
                1
            )
            .status
            .success()
    );
    assert!(!fixture.dir.join("artifact.json").exists());
    let mut source = fixture.json("source.json");
    source["models"]["HF/test"]["half_width"] = 0.0.into();
    std::fs::write(fixture.dir.join("bad-source.json"), source.to_string()).unwrap();
    assert!(
        !fixture
            .invoke(
                &["split", "bad-source.json", "plan.json", "artifact.json"],
                1
            )
            .status
            .success()
    );
    assert!(!fixture.dir.join("artifact.json").exists());
}

#[test]
fn verify_recomputes_numerical_evidence_and_rejects_fake_coverage() {
    let fixture = Fixture::new();
    assert!(
        fixture
            .invoke(&["split", "source.json", "plan.json", "artifact.json"], 1)
            .status
            .success()
    );
    let original = fixture.json("artifact.json");
    for mutation in 0..3 {
        let mut changed = original.clone();
        match mutation {
            0 => changed["coverage_verified"] = true.into(),
            1 => changed["models"]["HF/test"]["half_width"] = 1e100.into(),
            _ => changed["models"]["HF/test"]["validation"][0]["covered"] = true.into(),
        }
        std::fs::write(fixture.dir.join("tampered.json"), changed.to_string()).unwrap();
        assert!(
            !fixture
                .invoke(&["verify-split", "tampered.json"], 1)
                .status
                .success()
        );
    }
}

#[test]
fn standalone_recorded_estimate_has_exact_provenance_and_worker_identity() {
    let fixture = Fixture::new();
    fixture.query_fixture();
    let artifact = fixture.json("artifact.json");
    let mut first = None;
    for workers in [1, 2, 8] {
        let filename = format!("estimate-{workers}.json");
        let output = fixture.invoke(
            &["estimate-split", "artifact.json", "request.json", &filename],
            workers,
        );
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let bytes = std::fs::read(fixture.dir.join(&filename)).unwrap();
        if let Some(first) = &first {
            assert_eq!(&bytes, first);
        } else {
            first = Some(bytes);
        }
        let report = fixture.json(&filename);
        assert_eq!(report["schema"], "split-calibration-estimate/1");
        assert_eq!(report["coverage_verified"], false);
        assert_eq!(report["source_plan_hash"], artifact["source_plan_hash"]);
        assert_eq!(report["validation"], artifact["models"]["HF/test"]);
        for key in ["model_hash", "request_hash", "implementation"] {
            assert_eq!(report["estimator"][key], artifact["models"]["HF/test"][key]);
        }
        assert_eq!(report["prediction"]["median"], 1.5);
        assert_eq!(report["prediction"]["half_width"], 11.5);
        assert_eq!(report["prediction"]["sample_count"], 12);
        assert_eq!(report["prediction"]["request"]["method"], "HF");
        assert_eq!(report["validation"]["covered_count"], 0);
    }
}

#[test]
fn estimate_refuses_tampering_domain_drift_and_existing_output_paths() {
    let fixture = Fixture::new();
    fixture.query_fixture();
    let original = fixture.json("request.json");
    for (field, replacement) in [
        ("method", serde_json::json!("MP2")),
        ("basis", serde_json::json!("TEST")),
        ("quantity", serde_json::json!("reaction energy")),
        ("system_class", serde_json::json!("unknown")),
        ("units", serde_json::json!("dimensionless")),
        ("coverage", serde_json::json!(0.5)),
        ("unknown", serde_json::json!(true)),
    ] {
        let mut changed = original.clone();
        changed[field] = replacement;
        std::fs::write(fixture.dir.join("bad-request.json"), changed.to_string()).unwrap();
        assert!(
            !fixture
                .invoke(
                    &[
                        "estimate-split",
                        "artifact.json",
                        "bad-request.json",
                        "absent.json"
                    ],
                    1
                )
                .status
                .success()
        );
        assert!(!fixture.dir.join("absent.json").exists());
    }
    let mut changed = fixture.json("artifact.json");
    changed["models"]["HF/test"]["median"] = 0.0.into();
    std::fs::write(fixture.dir.join("tampered.json"), changed.to_string()).unwrap();
    assert!(
        !fixture
            .invoke(
                &[
                    "estimate-split",
                    "tampered.json",
                    "request.json",
                    "absent.json"
                ],
                1
            )
            .status
            .success()
    );
    assert!(!fixture.dir.join("absent.json").exists());
    for path in ["request.json", "source.json", "artifact.json"] {
        let before = std::fs::read(fixture.dir.join(path)).unwrap();
        assert!(
            !fixture
                .invoke(
                    &["estimate-split", "artifact.json", "request.json", path],
                    1
                )
                .status
                .success()
        );
        assert_eq!(std::fs::read(fixture.dir.join(path)).unwrap(), before);
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("absent.json", fixture.dir.join("alias.json")).unwrap();
        assert!(
            !fixture
                .invoke(
                    &[
                        "estimate-split",
                        "artifact.json",
                        "request.json",
                        "alias.json"
                    ],
                    1
                )
                .status
                .success()
        );
        assert!(!fixture.dir.join("absent.json").exists());
    }
}

#[test]
fn estimate_refuses_malformed_commands_and_bounded_nonfile_inputs() {
    let fixture = Fixture::new();
    fixture.query_fixture();
    let oversized = std::fs::File::create(fixture.dir.join("oversized.json")).unwrap();
    oversized
        .set_len(qemicore_uq::calibration::split::MAX_JSON_BYTES as u64 + 1)
        .unwrap();
    for args in [
        vec!["estimate-split"],
        vec!["estimate-split", "artifact.json", "request.json"],
        vec![
            "estimate-split",
            "artifact.json",
            "request.json",
            "absent.json",
            "extra",
        ],
        vec!["estimate-split", "artifact.json", ".", "absent.json"],
        vec![
            "estimate-split",
            "artifact.json",
            "oversized.json",
            "absent.json",
        ],
        vec![
            "estimate-split",
            "oversized.json",
            "request.json",
            "absent.json",
        ],
        vec![
            "estimate-split",
            "artifact.json",
            "missing.json",
            "absent.json",
        ],
    ] {
        assert!(!fixture.invoke(&args, 1).status.success(), "{args:?}");
        assert!(!fixture.dir.join("absent.json").exists());
    }
}

/// The same plan with consecutive observations of each partition declared as
/// one dependency group and one calibration score taken per group.
fn paired(mut plan: Plan) -> Plan {
    let mut groups = BTreeMap::new();
    for (partition, names) in [&plan.training, &plan.calibration, &plan.validation]
        .into_iter()
        .enumerate()
    {
        for (index, name) in names.iter().enumerate() {
            groups.insert(name.clone(), format!("pair-{partition}-{:02}", index / 2));
        }
    }
    plan.groups = groups;
    plan.unit = Unit::Group;
    plan
}

#[test]
fn group_unit_plans_build_replay_and_estimate_identically_across_workers() {
    let fixture = Fixture::new();
    fixture.query_fixture();
    let plan: Plan = serde_json::from_value(fixture.json("plan.json")).unwrap();
    let grouped = paired(plan);
    let text = serde_json::to_string_pretty(&grouped).unwrap();
    assert!(text.contains("\"unit\": \"group\""));
    std::fs::write(fixture.dir.join("group-plan.json"), text).unwrap();
    let (mut first, mut first_estimate) = (None, None);
    for workers in [1, 2, 8] {
        let filename = format!("group-{workers}.json");
        let output = fixture.invoke(
            &["split", "source.json", "group-plan.json", &filename],
            workers,
        );
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let bytes = std::fs::read(fixture.dir.join(&filename)).unwrap();
        if let Some(first) = &first {
            assert_eq!(&bytes, first);
        } else {
            first = Some(bytes.clone());
        }
        assert!(
            fixture
                .invoke(&["verify-split", &filename], workers)
                .status
                .success()
        );
        // Residuals 0..24: training median 1.5; calibration residuals 4..=15
        // score 2.5..=13.5 and the six pairs keep 3.5, 5.5, ..., 13.5, so rank
        // ceil(0.75 * 7) = 6 selects 13.5 (one by one: rank 10 of 12 -> 11.5).
        // The validation pairs score 15.5, 17.5, 19.5 and 21.5: none covered.
        let artifact =
            Artifact::from_json(&Ctx::new(), std::str::from_utf8(&bytes).unwrap()).unwrap();
        let model = &artifact.models()["HF/test"];
        assert_eq!(model.implementation, "native-group-split-conformal/1");
        assert_eq!(model.median.to_bits(), 1.5_f64.to_bits());
        assert_eq!(model.half_width.to_bits(), 13.5_f64.to_bits());
        let evidence = model.groups.as_ref().unwrap();
        assert_eq!(evidence.calibration_groups, 6);
        assert_eq!(evidence.covered_count, 0);
        let scores: Vec<u64> = evidence
            .validation
            .iter()
            .map(|g| g.score.to_bits())
            .collect();
        assert_eq!(scores, [15.5_f64, 17.5, 19.5, 21.5].map(f64::to_bits));
        assert!(evidence.validation.iter().all(|g| g.members == 2));
        let estimate = format!("group-estimate-{workers}.json");
        let output = fixture.invoke(
            &["estimate-split", &filename, "request.json", &estimate],
            workers,
        );
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let bytes = std::fs::read(fixture.dir.join(&estimate)).unwrap();
        if let Some(first) = &first_estimate {
            assert_eq!(&bytes, first);
        } else {
            first_estimate = Some(bytes);
        }
        let report = fixture.json(&estimate);
        assert_eq!(report["coverage_verified"], false);
        assert_eq!(
            report["estimator"]["implementation"],
            "native-group-split-conformal/1"
        );
        assert_eq!(report["prediction"]["half_width"], 13.5);
        // Calibration groups, not the twelve calibration observations.
        assert_eq!(report["prediction"]["sample_count"], 6);
        assert_eq!(report["validation"]["groups"]["calibration_groups"], 6);
        assert_eq!(report["validation"]["groups"]["covered_count"], 0);
        assert_eq!(
            report["validation"]["validation"].as_array().unwrap().len(),
            8
        );
    }
    // The plan without a unit is still the observation-level artifact, and
    // neither kind can be relabelled as the other.
    let plain = fixture.json("artifact.json");
    let grouped = fixture.json("group-1.json");
    assert!(plain["plan"].get("unit").is_none());
    assert!(plain["models"]["HF/test"].get("groups").is_none());
    assert_eq!(plain["models"]["HF/test"]["half_width"], 11.5);
    assert_eq!(grouped["plan"]["unit"], "group");
    assert_ne!(plain["source_plan_hash"], grouped["source_plan_hash"]);
    let mut relabelled = plain.clone();
    relabelled["plan"]["unit"] = "group".into();
    let mut stripped = grouped.clone();
    stripped["plan"].as_object_mut().unwrap().remove("unit");
    let mut inflated = grouped;
    inflated["models"]["HF/test"]["groups"]["covered_count"] = 4.into();
    for tampered in [relabelled, stripped, inflated] {
        std::fs::write(fixture.dir.join("tampered.json"), tampered.to_string()).unwrap();
        assert!(
            !fixture
                .invoke(&["verify-split", "tampered.json"], 1)
                .status
                .success()
        );
    }
}

#[test]
fn group_unit_refusals_for_too_few_groups_or_an_unknown_unit_write_nothing() {
    let fixture = Fixture::new();
    let plan: Plan = serde_json::from_value(fixture.json("plan.json")).unwrap();
    // Twelve calibration observations in two groups: rank ceil(0.75 * 3) = 3
    // of 2 does not exist, although one by one the same plan is accepted.
    let mut coarse = paired(plan);
    for (index, name) in coarse.calibration.iter().enumerate() {
        coarse
            .groups
            .insert(name.clone(), format!("half-{}", index / 6));
    }
    let mut unknown = serde_json::to_value(&coarse).unwrap();
    std::fs::write(fixture.dir.join("coarse.json"), unknown.to_string()).unwrap();
    unknown["unit"] = "cluster".into();
    std::fs::write(fixture.dir.join("unknown.json"), unknown.to_string()).unwrap();
    // The default is declared by omission; naming it is not a second spelling.
    let mut named = fixture.json("plan.json");
    named["unit"] = "observation".into();
    std::fs::write(fixture.dir.join("named.json"), named.to_string()).unwrap();
    // A label that differs only by a trailing space is not a seventh group.
    let mut padded = serde_json::to_value(paired(
        serde_json::from_value(fixture.json("plan.json")).unwrap(),
    ))
    .unwrap();
    padded["groups"]["r05"] = "pair-1-00 ".into();
    std::fs::write(fixture.dir.join("padded.json"), padded.to_string()).unwrap();
    for (plan, reason) in [
        ("coarse.json", "groups cannot support"),
        ("unknown.json", "unknown variant"),
        ("named.json", "declared by omitting `unit`"),
        ("padded.json", "leading or trailing whitespace"),
    ] {
        let output = fixture.invoke(&["split", "source.json", plan, "absent.json"], 1);
        assert!(!output.status.success(), "{plan}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(reason), "{plan}: {stderr}");
        assert!(!fixture.dir.join("absent.json").exists());
    }
    // The same holds for a stored artifact: neither the named default nor a
    // null group report verifies, so one fit has one document.
    assert!(
        fixture
            .invoke(&["split", "source.json", "plan.json", "plain.json"], 1)
            .status
            .success()
    );
    let plain = fixture.json("plain.json");
    std::fs::write(fixture.dir.join("canonical.json"), plain.to_string()).unwrap();
    assert!(
        fixture
            .invoke(&["verify-split", "canonical.json"], 1)
            .status
            .success()
    );
    let mut named = plain.clone();
    named["plan"]["unit"] = "observation".into();
    let mut null = plain;
    null["models"]["HF/test"]["groups"] = serde_json::Value::Null;
    for (aliased, reason) in [
        (named, "declared by omitting `unit`"),
        (null, "invalid artifact JSON"),
    ] {
        std::fs::write(fixture.dir.join("aliased.json"), aliased.to_string()).unwrap();
        let output = fixture.invoke(&["verify-split", "aliased.json"], 1);
        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(reason), "{stderr}");
    }
    coarse.unit = Unit::Observation;
    std::fs::write(
        fixture.dir.join("observation.json"),
        serde_json::to_string(&coarse).unwrap(),
    )
    .unwrap();
    assert!(
        fixture
            .invoke(
                &["split", "source.json", "observation.json", "present.json"],
                1
            )
            .status
            .success()
    );
}

#[test]
fn group_unit_artifact_reaches_an_energy_job_only_as_an_unverified_transfer() {
    use qemicore_common::schema::{
        error_term::{CalibrationStatus, ConfidenceBasis, TermKind},
        job::JobSpec,
        result::Status,
    };
    // Software wiring only: the synthetic fixture's residuals are 0..24 for
    // every model, so the paired fit is median 1.5 and half-width 13.5 as above.
    let stored = Artifact::from_json(
        &Ctx::new(),
        include_str!("../../../tests/fixtures/split-calibration-synthetic.json"),
    )
    .unwrap();
    let grouped =
        Artifact::build(&Ctx::new(), stored.source(), &paired(stored.plan().clone())).unwrap();
    let job = |artifact: &Artifact| -> JobSpec {
        let artifact: serde_json::Value =
            serde_json::from_str(&artifact.to_json().unwrap()).unwrap();
        serde_json::from_value(serde_json::json!({
            "mol":{"geom":"H 0 0 0\nH 0 0 0.74"},
            "method":{"method":"RHF","basis":"STO-3G"},
            "engine":{"stability":{"mode":"off"}},
            "task":{"split_calibration":{"artifact":artifact}}
        }))
        .unwrap()
    };
    let mut energies = Vec::new();
    for (artifact, implementation, samples, minus, plus) in [
        (&stored, "native-split-conformal/1", 12, 13.0_f64, 10.0_f64),
        (&grouped, "native-group-split-conformal/1", 6, 15.0, 12.0),
    ] {
        let ctx = Ctx::new();
        let result = qemicore_workflow::execute(&ctx, &job(artifact)).unwrap();
        assert_eq!(result.status, Status::Ok, "{:?}", result.error);
        energies.push(result.energy.total.to_bits());
        let terms: Vec<_> = result
            .unc
            .terms
            .iter()
            .filter(|term| term.kind == TermKind::Method)
            .collect();
        assert_eq!(terms.len(), 1);
        let term = terms[0];
        // Median + width below, width - median above; never job coverage.
        assert_eq!(term.minus.to_bits(), minus.to_bits());
        assert_eq!(term.plus.to_bits(), plus.to_bits());
        assert_eq!(term.basis, ConfidenceBasis::Heuristic);
        assert_eq!(term.coverage, None);
        let info = term.calibration.as_ref().unwrap();
        assert_eq!(info.status, CalibrationStatus::Unverified);
        assert_eq!(info.model, "RHF/STO-3G");
        assert_eq!(info.sample_count, samples);
        assert_eq!(
            info.estimator.as_ref().unwrap().implementation,
            implementation
        );
        // The artifact counts stay observation counts for either unit.
        let evidence = info.split_artifact.as_ref().unwrap();
        assert_eq!(evidence.source_plan_hash, artifact.source_plan_hash());
        assert_eq!(
            (
                evidence.training_count,
                evidence.calibration_count,
                evidence.validation_count,
                evidence.covered_count
            ),
            (4, 12, 8, 0)
        );
        assert!(
            result
                .warnings
                .iter()
                .any(|warning| warning.code == "CALIBRATION_UNVERIFIED")
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    assert_eq!(energies[0], energies[1]);
    // An artifact that names the default unit would be the same fit under a
    // second job identity; it does not get as far as a result.
    let canonical = job(&stored);
    let mut named = serde_json::to_value(&canonical).unwrap();
    assert!(
        named["task"]["split_calibration"]["artifact"]["plan"]
            .get("unit")
            .is_none()
    );
    named["task"]["split_calibration"]["artifact"]["plan"]["unit"] = "observation".into();
    let named: JobSpec = serde_json::from_value(named).unwrap();
    assert_ne!(
        named.content_hash().unwrap().to_string(),
        canonical.content_hash().unwrap().to_string()
    );
    let outcome = qemicore_workflow::execute(&Ctx::new(), &named);
    let refusal = match outcome {
        Err(error) => error.to_string(),
        Ok(result) => {
            assert_ne!(result.status, Status::Ok);
            format!("{:?}", result.error)
        }
    };
    assert!(refusal.contains("declared by omitting `unit`"), "{refusal}");
}
