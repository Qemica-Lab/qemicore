use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use std::sync::Arc;

fn fixture() -> JobSpec {
    let artifact: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/split-calibration-synthetic.json"
    ))
    .unwrap();
    serde_json::from_value(serde_json::json!({
        "mol":{"geom":"H 0 0 0\nH 0 0 0.74"},
        "method":{"method":"RHF","basis":"STO-3G"},
        "engine":{"stability":{"mode":"off"}},
        "task":{"split_calibration":{"artifact":artifact}}
    }))
    .unwrap()
}

#[test]
fn replayed_term_is_owned_and_matches_exact_model_and_validation_evidence() {
    let job = fixture();
    let ctx = Ctx::new();
    let prepared = prepare(&ctx, &job).unwrap().unwrap();
    assert_eq!(ctx.memory().used(), OUTPUT_BYTES);
    assert_eq!(prepared.term.minus.to_bits(), 13.0_f64.to_bits());
    assert_eq!(prepared.term.plus.to_bits(), 10.0_f64.to_bits());
    assert_eq!(prepared.term.coverage, None);
    let info = prepared.term.calibration.as_ref().unwrap();
    assert_eq!(info.status, CalibrationStatus::Unverified);
    assert_eq!(info.model, "RHF/STO-3G");
    let evidence = info.split_artifact.as_ref().unwrap();
    assert_eq!(
        (
            evidence.training_count,
            evidence.calibration_count,
            evidence.validation_count,
            evidence.covered_count
        ),
        (4, 12, 8, 0)
    );
    assert!(prepared.peak_bytes > OUTPUT_BYTES);
    drop(prepared);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn preparation_quote_funds_exact_and_occupied_replays_and_refunds() {
    let job = fixture();
    let bytes = prepare(&Ctx::new(), &job).unwrap().unwrap().peak_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let first = prepare(&ctx, &job).unwrap().unwrap();
    assert_eq!(ctx.memory().used(), OUTPUT_BYTES);
    // Force an independently held quota to consume the entire replay allowance.
    let held = ctx.reserve_memory(bytes - OUTPUT_BYTES).unwrap();
    assert_eq!(prepare(&ctx, &job).unwrap_err().code(), "MEM_EXCEEDED");
    drop(held);
    drop(first);
    assert_eq!(ctx.memory().used(), 0);
    assert!(prepare(&ctx, &job).unwrap().is_some());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn replay_and_stage_exit_cancellation_never_publishes_a_term() {
    struct Cancel {
        root: Ctx,
        exit: bool,
    }
    impl ProgressSink for Cancel {
        fn emit(&self, progress: &Progress) {
            let edge = if self.exit {
                matches!(progress.detail, Detail::Leave { .. })
            } else {
                matches!(progress.detail, Detail::Enter)
            };
            if progress.stage.ends_with("calibration/split") && edge {
                self.root.cancel_token().cancel();
            }
        }
    }
    for exit in [false, true] {
        for corrupt in [false, true] {
            let root = Ctx::new();
            let ctx = root.clone().with_progress(Arc::new(Cancel {
                root: root.clone(),
                exit,
            }));
            let mut job = fixture();
            if corrupt {
                job.task.split_calibration.as_mut().unwrap().artifact["coverage_verified"] =
                    true.into();
            }
            assert_eq!(prepare(&ctx, &job).unwrap_err().code(), "CANCELLED");
            assert_eq!(root.memory().used(), 0);
        }
    }
}

#[test]
fn input_bounds_and_tampered_or_incompatible_artifacts_are_refused() {
    let ctx = Ctx::new();
    for change in 0..7 {
        let mut job = fixture();
        let artifact = &mut job.task.split_calibration.as_mut().unwrap().artifact;
        match change {
            0 => artifact["coverage_verified"] = true.into(),
            1 => artifact["models"]["RHF/STO-3G"]["median"] = 0.0.into(),
            2 => artifact["source"]["engine"] = "different".into(),
            3 => artifact["plan"]["units"] = "dimensionless".into(),
            4 => artifact["models"]["RHF/STO-3G"]["covered_count"] = 8.into(),
            5 => *artifact = serde_json::json!("not an object"),
            _ => {
                for _ in 0..34 {
                    *artifact = serde_json::json!([artifact.take()]);
                }
            }
        }
        assert!(prepare(&ctx, &job).is_err(), "change {change}");
        assert_eq!(ctx.memory().used(), 0);
    }
    assert!(
        json_bound(
            &ctx,
            &serde_json::json!("x".repeat(MAX_JSON_BYTES / 6 + 1)),
            0,
            &mut 0
        )
        .is_err()
    );
    assert!(json_bound(&ctx, &serde_json::Value::Null, 0, &mut 1_048_576).is_err());
}

#[test]
fn resolved_spin_functional_and_correlation_bindings_are_distinct() {
    let mut job = fixture();
    for (method, functional, mult, geom, key) in [
        ("HF", "", 1, "H 0 0 0\nH 0 0 0.74", "RHF"),
        ("HF", "", 2, "H 0 0 0", "UHF"),
        ("ROHF", "", 2, "Li 0 0 0", "ROHF"),
        ("RHF", "PBE", 1, "H 0 0 0\nH 0 0 0.74", "RKS-PBE"),
        ("UHF", "PBE", 2, "H 0 0 0", "UKS-PBE"),
        ("MP2", "", 1, "H 0 0 0\nH 0 0 0.74", "RMP2"),
        ("MP2", "", 2, "Li 0 0 0", "UMP2"),
    ] {
        job.method.method = method.into();
        job.method.functional = functional.into();
        job.mol.mult = mult;
        job.mol.geom = geom.into();
        let prepared = prepare(&Ctx::new(), &job).unwrap().unwrap();
        assert_eq!(
            prepared.term.calibration.unwrap().model,
            format!("{key}/STO-3G")
        );
    }
    job.method.basis = "6-31G".into();
    assert!(prepare(&Ctx::new(), &job).is_err());
}

#[test]
fn validly_rebuilt_foreign_engine_units_and_observables_do_not_transfer() {
    let original = fixture();
    let text = original
        .task
        .split_calibration
        .as_ref()
        .unwrap()
        .artifact
        .to_string();
    let artifact = Artifact::from_json(&Ctx::new(), &text).unwrap();
    for change in 0..3 {
        let mut source = artifact.source().clone();
        let mut plan = artifact.plan().clone();
        match change {
            0 => source.engine = "other-version".into(),
            1 => plan.units = ResidualUnits::Dimensionless,
            _ => source.models.get_mut("RHF/STO-3G").unwrap().quantity = "reaction energy".into(),
        }
        let rebuilt = Artifact::build(&Ctx::new(), &source, &plan).unwrap();
        let mut job = original.clone();
        job.task.split_calibration.as_mut().unwrap().artifact =
            serde_json::from_str(&rebuilt.to_json().unwrap()).unwrap();
        assert_eq!(
            prepare(&Ctx::new(), &job).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
}
