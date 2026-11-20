use super::*;
use serde_json::Value;

#[test]
fn exact_combined_capacity_passes_and_one_short_refuses_for_both_peak_branches() {
    let source = small([true; 3]);
    let original = spec();
    let r = memory_plan(2, &original).unwrap().retained_bytes;
    for quota in [original.workspace_bytes, 2 * r] {
        let spec = Spec {
            workspace_bytes: quota,
            ..original
        };
        let memory = memory_plan(2, &spec).unwrap();
        assert_eq!(memory.retained_bytes, r);
        assert_eq!(memory.serialization_bytes, r);
        assert_eq!(memory.required_bytes, r + quota.max(r));
        let short = Ctx::new().with_memory_limit(memory.required_bytes - 1);
        assert_eq!(
            run_report(&short, &source, &spec).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
        let exact = Ctx::new().with_memory_limit(memory.required_bytes + MemoryBudget::THRESHOLD);
        let caller = Reservation::new(&exact, MemoryBudget::THRESHOLD).unwrap();
        let report = run_report(&exact, &source, &spec).unwrap();
        assert_eq!(exact.memory().used(), caller.bytes() + r);
        report.to_json().unwrap();
        report.content_hash().unwrap();
        assert_eq!(exact.memory().used(), caller.bytes() + r);
        drop(report);
        assert_eq!(exact.memory().used(), caller.bytes());
        drop(caller);
        assert_eq!(exact.memory().used(), 0);
    }
}

#[test]
fn serialization_and_hash_recheck_current_parent_capacity_and_cancellation() {
    let source = small([true; 3]);
    let spec = spec();
    let ctx = parent(&source, &spec);
    let report = run_report(&ctx, &source, &spec).unwrap();
    let memory = report.memory_plan();
    let remaining = memory.required_bytes - memory.retained_bytes;
    let caller = Reservation::new(&ctx, remaining - 1).unwrap();
    assert_eq!(report.to_json().unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(report.content_hash().unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(ctx.memory().used(), memory.retained_bytes + caller.bytes());
    drop(caller);
    report.to_json().unwrap();
    report.content_hash().unwrap();
    ctx.cancel_token().cancel();
    assert_eq!(report.to_json().unwrap_err().code(), "CANCELLED");
    assert_eq!(report.content_hash().unwrap_err().code(), "CANCELLED");
    assert_eq!(ctx.memory().used(), memory.retained_bytes);
    drop(report);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn report_memory_plan_checks_every_record_family_and_arithmetic_overflow() {
    let original = spec();
    let baseline = memory_plan(2, &original).unwrap();
    let p = original.policy;
    let records = p.fitting.max_frames
        + p.fitting.max_groups
        + p.cross_validation.max_donors
        + p.cross_validation.max_checks
        + p.selection.max_comparisons
        + 2
        + 384;
    assert_eq!(
        baseline.retained_bytes,
        MemoryBudget::THRESHOLD + 16_384 * records
    );
    assert_eq!(
        memory_plan(3, &original).unwrap().retained_bytes,
        baseline.retained_bytes + 16_384
    );
    for field in 0..5 {
        let mut changed = original;
        match field {
            0 => changed.policy.fitting.max_frames += 1,
            1 => changed.policy.fitting.max_groups += 1,
            2 => changed.policy.cross_validation.max_donors += 1,
            3 => changed.policy.cross_validation.max_checks += 1,
            _ => changed.policy.selection.max_comparisons += 1,
        }
        assert_eq!(
            memory_plan(2, &changed).unwrap().retained_bytes,
            baseline.retained_bytes + 16_384
        );
    }
    assert!(memory_plan(0, &original).is_err());
    assert!(
        memory_plan(
            2,
            &Spec {
                workspace_bytes: 0,
                ..original
            }
        )
        .is_err()
    );
    assert!(
        memory_plan(
            2,
            &Spec {
                workspace_bytes: u64::MAX,
                ..original
            }
        )
        .is_err()
    );
    let mut overflowing = original;
    overflowing.policy.cross_validation.max_checks = u64::MAX / 8192;
    controls(&overflowing.policy).unwrap();
    assert!(
        matches!(memory_plan(2,&overflowing),Err(QError::InvalidInput {message,..}) if message.contains("report storage size overflow"))
    );
    if usize::BITS >= 64 {
        assert!(memory_plan(usize::MAX, &original).is_err());
    }
}

fn nodes(value: &Value) -> usize {
    1 + match value {
        Value::Object(m) => m.values().map(nodes).sum(),
        Value::Array(a) => a.iter().map(nodes).sum(),
        _ => 0,
    }
}

fn worst_payload(value: &mut Value) {
    match value {
        Value::Object(m) => {
            for v in m.values_mut() {
                worst_payload(v);
            }
        }
        Value::Array(a) => {
            for v in a {
                worst_payload(v);
            }
        }
        Value::String(s) => *s = "f".repeat(64), // Includes hashes and overbounds 40-byte exact integers.
        Value::Number(_) => *value = serde_json::json!(-f64::MAX),
        _ => {}
    }
}

fn record(mut value: Value) -> usize {
    worst_payload(&mut value);
    let n = nodes(&value);
    assert!(n < 64, "record has {n} nodes: {value}");
    assert!(
        2 * serde_json::to_vec(&value).unwrap().len() <= 16_384,
        "text plus growth slack"
    );
    assert!(
        n * 256 <= 16_384,
        "conservative fixed-key value-tree allowance"
    );
    n
}

#[test]
fn concrete_report_records_and_selected_arrays_fit_the_partitioned_storage_envelope() {
    let source = small([true; 3]);
    let spec = spec();
    let ctx = parent(&source, &spec);
    let report = run_report(&ctx, &source, &spec).unwrap();
    let mut value = serde_json::to_value(report.document()).unwrap();
    let candidate_nodes = value["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .cloned()
        .map(record)
        .max()
        .unwrap();
    for frame in value["frames"].as_array_mut().unwrap() {
        if let Some(groups) = frame["outcome"].get_mut("groups") {
            for group in groups.as_array_mut().unwrap() {
                if let Some(checks) = group["cross_validation"].get_mut("checks") {
                    for check in checks.as_array().unwrap() {
                        record(check.clone());
                    }
                    *checks = serde_json::json!([]);
                }
                // Candidate/frontier entries are charged to the original group.
                assert!(record(group.clone()) + candidate_nodes + 1 < 64);
            }
            *groups = serde_json::json!([]);
        }
        record(frame.clone());
    }
    for key in ["donors", "relations"] {
        for item in value[key].as_array().unwrap() {
            record(item.clone());
        }
    }
    let w = &mut value["decision"]["witness"];
    assert!(w.is_object());
    let mut per_site_nodes = 0;
    for geometry in ["fitted_source", "supplied_primitive"] {
        per_site_nodes += w[geometry]["sites"]
            .as_array()
            .unwrap()
            .iter()
            .cloned()
            .map(record)
            .max()
            .unwrap();
        w[geometry]["sites"] = serde_json::json!([]);
    }
    per_site_nodes += w["fractional_corrections"]
        .as_array()
        .unwrap()
        .iter()
        .cloned()
        .map(record)
        .max()
        .unwrap();
    w["fractional_corrections"] = serde_json::json!([]);
    for key in ["representatives", "mapping", "images"] {
        per_site_nodes += w["frame"][key]
            .as_array()
            .unwrap()
            .iter()
            .cloned()
            .map(record)
            .max()
            .unwrap();
        w["frame"][key] = serde_json::json!([]);
    }
    assert!(per_site_nodes < 64);
    for op in w["operations"].as_array().unwrap() {
        record(op.clone());
    }
    w["operations"] = serde_json::json!([]);
    for key in ["frames", "donors", "candidates", "frontier", "relations"] {
        value[key] = serde_json::json!([]);
    }
    worst_payload(&mut value);
    assert!(u64::try_from(nodes(&value) * 256).unwrap() < MemoryBudget::THRESHOLD);
    assert!(
        u64::try_from(2 * serde_json::to_vec(&value).unwrap().len()).unwrap()
            < MemoryBudget::THRESHOLD
    );
    assert!(std::mem::size_of::<doc::Frame>() < 16_384);
    assert!(std::mem::size_of::<doc::Group>() + std::mem::size_of::<doc::Candidate>() + 8 < 16_384);
    assert!(std::mem::size_of::<doc::Check>() < 16_384);
    assert!(std::mem::size_of::<doc::Relation>() < 16_384);
    assert!(
        std::mem::size_of::<doc::Selected>() < usize::try_from(MemoryBudget::THRESHOLD).unwrap()
    );
}

#[test]
fn extreme_exact_origin_and_rejection_payloads_remain_within_single_record_allowances() {
    let origin = doc::ExactOrigin {
        numerators: [i128::MAX.into(), i128::MIN.into(), 0_i128.into()],
        denominator: i128::MAX.into(),
    };
    record(
        serde_json::to_value(doc::ContainmentOutcome::OriginSearch {
            included_at: Some(origin),
            constraint_rank: u64::MAX,
            candidates: u64::MAX,
            pair_tests: u64::MAX,
        })
        .unwrap(),
    );
    record(
        serde_json::to_value(doc::FrameRejection::DuplicateTranslation {
            first_operation: u64::MAX,
            second_operation: u64::MAX,
            residue: [i64::MIN, i64::MAX, 0],
            denominator: u32::MAX,
        })
        .unwrap(),
    );
    record(
        serde_json::to_value(doc::FitOutcome::Unresolved {
            iterations: u32::MAX,
            products: u64::MAX,
        })
        .unwrap(),
    );
    record(
        serde_json::to_value(doc::Check::NotValidated {
            donor: doc::Index {
                frame: u64::MAX,
                group: u64::MAX,
            },
            products: u64::MAX,
        })
        .unwrap(),
    );
    record(
        serde_json::to_value(doc::CrossEvidence::Rejected {
            collision: doc::AffineCollision {
                first_operation: u64::MAX,
                second_operation: u64::MAX,
                residue: [i64::MIN; 3],
                denominator: u32::MAX,
            },
        })
        .unwrap(),
    );
}
