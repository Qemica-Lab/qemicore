use super::*;
use crate::ErrorModel;

fn fixture() -> (Calibration, Plan) {
    let reactions: Vec<String> = (0..24).map(|i| format!("r{i:02}")).collect();
    let source = Calibration {
        schema: super::super::SCHEMA.into(),
        engine: "native-test".into(),
        reference: "exact fixture".into(),
        reference_note: "Synthetic, not chemical validation".into(),
        reactions: reactions.clone(),
        models: ["HF", "MP2"]
            .into_iter()
            .map(|method| {
                let scale = if method == "HF" { 1.0 } else { -2.0 };
                let model = ErrorModel::fit(
                    method,
                    "test",
                    "exact fixture",
                    "energy",
                    (0..24).map(|i| f64::from(i) * scale).collect(),
                    0.75,
                )
                .unwrap();
                (Calibration::key(method, "test"), model)
            })
            .collect(),
    };
    let plan = Plan {
        schema: PLAN_SCHEMA.into(),
        dataset: "native synthetic".into(),
        system_class: "declared test class".into(),
        units: ResidualUnits::Hartree,
        coverage: 0.75,
        training: reactions[..4].to_vec(),
        calibration: reactions[4..16].to_vec(),
        validation: reactions[16..].to_vec(),
        groups: reactions
            .iter()
            .map(|name| (name.clone(), name.clone()))
            .collect(),
        unit: Unit::Observation,
    };
    (source, plan)
}

fn request(artifact: &Artifact, method: &str) -> estimator::Request {
    let model = &artifact.source().models[&Calibration::key(method, "test")];
    estimator::Request {
        method: method.into(),
        basis: model.basis.clone(),
        quantity: model.quantity.clone(),
        system_class: artifact.plan().system_class.clone(),
        units: artifact.plan().units,
        coverage: artifact.plan().coverage,
    }
}

#[test]
fn recorded_artifact_queries_match_fits_replay_and_benchmark_only_terms() {
    use qemicore_common::schema::error_term::{CalibrationStatus, TermKind};
    let (source, plan) = fixture();
    let ctx = Ctx::new();
    let artifact = Artifact::build(&ctx, &source, &plan).unwrap();
    let replay = Artifact::from_json(&ctx, &artifact.to_json().unwrap()).unwrap();
    for method in ["HF", "MP2"] {
        let mut query = request(&artifact, method);
        query.method.make_ascii_lowercase();
        let recorded = artifact.estimate(&query).unwrap();
        assert_eq!(recorded, replay.estimate(&query).unwrap());
        let fitted = &artifact.models()[&Calibration::key(method, "test")];
        assert_eq!(recorded.record().model_hash, fitted.model_hash);
        assert_eq!(recorded.record().request_hash, fitted.request_hash);
        assert_eq!(recorded.record().implementation, fitted.implementation);
        let prediction = recorded.prediction();
        assert_eq!(prediction.request.method, method);
        assert_eq!(prediction.median.to_bits(), fitted.median.to_bits());
        assert_eq!(prediction.half_width.to_bits(), fitted.half_width.to_bits());
        assert_eq!(prediction.sample_count, plan.calibration.len());
        let term = recorded.energy_term(TermKind::Method, None).unwrap();
        assert_eq!(
            term.calibration.unwrap().status,
            CalibrationStatus::BenchmarkOnly
        );
        assert!(
            recorded
                .energy_term(
                    TermKind::Method,
                    Some(qemicore_common::units::Energy::hartree(1.0))
                )
                .is_err()
        );
    }
}

#[test]
fn artifact_queries_refuse_every_domain_mismatch_without_refitting_coverage() {
    let (source, plan) = fixture();
    let artifact = Artifact::build(&Ctx::new(), &source, &plan).unwrap();
    let valid = request(&artifact, "HF");
    for mutation in 0..9 {
        let mut query = valid.clone();
        match mutation {
            0 => query.method = "DFT".into(),
            1 => query.basis = "TEST".into(),
            2 => query.quantity = "reaction energy".into(),
            3 => query.system_class = "other population".into(),
            4 => query.units = ResidualUnits::Dimensionless,
            5 => query.coverage = 0.5,
            6 => query.coverage = f64::from_bits(query.coverage.to_bits() + 1),
            7 => query.coverage = f64::NAN,
            _ => query.method = "x".repeat(MAX_METADATA + 1),
        }
        assert_eq!(
            artifact.estimate(&query).unwrap_err().code(),
            "INVALID_INPUT",
            "mutation {mutation}"
        );
        assert_eq!(artifact.storage.memory().used(), 0);
    }
    assert!(artifact.estimate(&valid).is_ok());
}

#[test]
fn artifact_query_scratch_is_funded_contended_cancelled_and_refunded() {
    let (source, plan) = fixture();
    let bytes = workspace_bytes(&Ctx::new(), &source, &plan).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let artifact = Artifact::build(&ctx, &source, &plan).unwrap();
    let query = request(&artifact, "HF");
    let first = artifact.estimate(&query).unwrap();
    assert_eq!(ctx.memory().used(), bytes);
    assert_eq!(artifact.storage.memory().used(), 0);
    // Parent-funded quotas account even one byte; the tensor Reservation
    // deliberately ignores allocations below its small-buffer threshold.
    let held = artifact.storage.reserve_memory(1).unwrap();
    assert_eq!(
        artifact.estimate(&query).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(artifact.storage.memory().used(), 1);
    drop(held);
    assert_eq!(artifact.estimate(&query).unwrap(), first);
    ctx.cancel_token().cancel();
    assert_eq!(artifact.estimate(&query).unwrap_err().code(), "CANCELLED");
    assert_eq!(artifact.storage.memory().used(), 0);
    drop(artifact);
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(first.prediction().sample_count, 12);
}

#[test]
fn dimensionless_artifact_estimates_require_explicit_energy_scale() {
    use qemicore_common::{schema::error_term::TermKind, units::Energy};
    let (source, mut plan) = fixture();
    plan.units = ResidualUnits::Dimensionless;
    let artifact = Artifact::build(&Ctx::new(), &source, &plan).unwrap();
    let recorded = artifact.estimate(&request(&artifact, "HF")).unwrap();
    assert!(recorded.energy_term(TermKind::Method, None).is_err());
    let term = recorded
        .energy_term(TermKind::Method, Some(Energy::hartree(2.0)))
        .unwrap();
    assert_eq!(
        term.calibration
            .unwrap()
            .estimator
            .unwrap()
            .scale_hartree
            .unwrap()
            .to_bits(),
        2.0_f64.to_bits()
    );
    assert_eq!(recorded.record().residual_units, "dimensionless");
}

#[test]
fn explicit_three_way_fit_keeps_uncovered_validation_observations() {
    let (source, plan) = fixture();
    let ctx = Ctx::new();
    let artifact = Artifact::build(&ctx, &source, &plan).unwrap();
    assert_eq!(artifact.source(), &source);
    assert_eq!(artifact.plan(), &plan);
    let hf = &artifact.models()["HF/test"];
    assert_eq!(hf.median.to_bits(), 1.5_f64.to_bits());
    assert_eq!(hf.half_width.to_bits(), 11.5_f64.to_bits());
    assert_eq!(hf.covered_count, 0);
    assert_eq!(hf.observed_fraction.to_bits(), 0.0_f64.to_bits());
    for (i, row) in hf.validation.iter().enumerate() {
        assert_eq!(row.observation, format!("r{:02}", i + 16));
        assert_eq!(row.score.to_bits(), (i as f64 + 14.5).to_bits());
        assert!(!row.covered);
    }
    let mp2 = &artifact.models()["MP2/test"];
    assert_eq!(mp2.median.to_bits(), (-3.0_f64).to_bits());
    assert_eq!(mp2.half_width.to_bits(), 23.0_f64.to_bits());
    assert!(ctx.memory().used() > 0);
    drop(artifact);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn validation_values_never_fit_bias_or_width_but_do_change_artifact_identity() {
    let (mut source, plan) = fixture();
    let ctx = Ctx::new();
    let before = Artifact::build(&ctx, &source, &plan).unwrap();
    let old = &source.models["HF/test"];
    let mut residuals = old.residuals.clone();
    residuals[16..].fill(13.0); // Score 11.5 lies exactly on the boundary.
    source.models.insert(
        "HF/test".into(),
        ErrorModel::fit(
            "HF",
            "test",
            &old.reference,
            &old.quantity,
            residuals,
            old.coverage,
        )
        .unwrap(),
    );
    let after = Artifact::build(&ctx, &source, &plan).unwrap();
    let (old, new) = (&before.models()["HF/test"], &after.models()["HF/test"]);
    assert_eq!(old.model_hash, new.model_hash);
    assert_eq!(old.request_hash, new.request_hash);
    assert_eq!(old.median.to_bits(), new.median.to_bits());
    assert_eq!(old.half_width.to_bits(), new.half_width.to_bits());
    assert_eq!(new.covered_count, 8);
    assert_eq!(new.observed_fraction.to_bits(), 1.0_f64.to_bits());
    assert_ne!(before.source_plan_hash(), after.source_plan_hash());
    assert_eq!(
        before.estimate(&request(&before, "HF")).unwrap(),
        after.estimate(&request(&after, "HF")).unwrap()
    );
}

#[test]
fn omissions_duplicates_unknown_names_and_cross_partition_groups_are_refused() {
    let (source, plan) = fixture();
    let ctx = Ctx::new();
    for mutation in 0..8 {
        let mut changed = plan.clone();
        match mutation {
            0 => {
                changed.validation.pop();
            }
            1 => changed.validation[0] = changed.training[0].clone(),
            2 => changed.calibration[0] = "absent".into(),
            3 => {
                changed.groups.remove("r00");
            }
            4 => {
                changed.groups.insert("foreign".into(), "foreign".into());
            }
            5 => {
                changed.groups.insert("r16".into(), "r00".into());
            }
            6 => {
                changed.training.clear();
            }
            _ => {
                changed.groups.insert("r16".into(), " ".into());
            }
        }
        assert!(
            Artifact::build(&ctx, &source, &changed).is_err(),
            "mutation {mutation}"
        );
    }
    let mut grouped = plan;
    grouped.groups.insert("r01".into(), "r00".into());
    assert!(Artifact::build(&ctx, &source, &grouped).is_ok());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn native_replay_rejects_each_changed_summary_assessment_or_input() {
    let (source, plan) = fixture();
    let ctx = Ctx::new();
    let artifact = Artifact::build(&ctx, &source, &plan).unwrap();
    let json = artifact.to_json().unwrap();
    let back = Artifact::from_json(&ctx, &json).unwrap();
    assert_eq!(back.to_json().unwrap(), json);
    let original: serde_json::Value = serde_json::from_str(&json).unwrap();
    for mutation in 0..14 {
        let mut changed = original.clone();
        match mutation {
            0 => changed["models"]["HF/test"]["median"] = 0.0.into(),
            1 => changed["models"]["HF/test"]["half_width"] = 12.0.into(),
            2 => changed["models"]["HF/test"]["validation"][0]["covered"] = true.into(),
            3 => changed["models"]["HF/test"]["validation"][0]["score"] = 0.0.into(),
            4 => changed["models"]["HF/test"]["covered_count"] = 8.into(),
            5 => changed["models"]["HF/test"]["observed_fraction"] = 1.0.into(),
            6 => changed["models"]["HF/test"]["model_hash"] = "0".repeat(64).into(),
            7 => changed["models"]["HF/test"]["request_hash"] = "0".repeat(64).into(),
            8 => changed["source_plan_hash"] = "0".repeat(64).into(),
            9 => changed["source"]["engine"] = "different".into(),
            10 => changed["plan"]["groups"]["r00"] = "new group".into(),
            11 => changed["coverage_verified"] = true.into(),
            12 => changed["schema"] = "split-calibration/unknown".into(),
            _ => changed["unknown"] = true.into(),
        }
        assert!(
            Artifact::from_json(&ctx, &changed.to_string()).is_err(),
            "mutation {mutation}"
        );
    }
    drop(back);
    drop(artifact);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn invalid_legacy_source_or_unsupported_requested_coverage_never_produces_artifact() {
    let (source, plan) = fixture();
    let ctx = Ctx::new();
    for mutation in 0..7 {
        let mut changed = source.clone();
        match mutation {
            0 => changed.models.get_mut("HF/test").unwrap().half_width += 1.0,
            1 => changed.models.get_mut("HF/test").unwrap().residuals[23] = f64::NAN,
            2 => {
                changed.models.get_mut("HF/test").unwrap().residuals.pop();
            }
            3 => changed.reactions[1] = changed.reactions[0].clone(),
            4 => changed.schema = "unknown".into(),
            5 => {
                changed.models.clear();
            }
            _ => {
                let model = changed.models.remove("HF/test").unwrap();
                changed.models.insert("hf/test".into(), model);
            }
        }
        assert!(
            Artifact::build(&ctx, &changed, &plan).is_err(),
            "mutation {mutation}"
        );
    }
    for coverage in [0.0, 1.0, f64::NAN, 0.999] {
        let mut changed = plan.clone();
        changed.coverage = coverage;
        assert!(Artifact::build(&ctx, &source, &changed).is_err());
    }
}

#[test]
fn construction_and_replay_admission_cancellation_and_refunds() {
    let (source, plan) = fixture();
    let bytes = workspace_bytes(&Ctx::new(), &source, &plan).unwrap();
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        Artifact::build(&short, &source, &plan).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(bytes);
    let artifact = Artifact::build(&exact, &source, &plan).unwrap();
    assert_eq!(artifact.retained_bytes(), bytes);
    assert_eq!(exact.memory().used(), bytes);
    assert!(Artifact::build(&exact, &source, &plan).is_err());
    let serializing =
        Reservation::new(&artifact.storage, artifact.storage.memory().limit()).unwrap();
    assert_eq!(artifact.to_json().unwrap_err().code(), "MEM_EXCEEDED");
    drop(serializing);
    let json = artifact.to_json().unwrap();
    assert_eq!(
        artifact.replay_workspace_bytes(json.len()).unwrap(),
        (json.len() as u64 * 32 + (32 << 20)).next_multiple_of(1 << 20) + bytes,
    );
    assert!(artifact.replay_workspace_bytes(MAX_JSON_BYTES + 1).is_err());
    drop(artifact);
    assert_eq!(exact.memory().used(), 0);
    let held = Reservation::new(&exact, 1 << 20).unwrap();
    assert!(Artifact::build(&exact, &source, &plan).is_err());
    drop(held);
    let replay_bytes = (json.len() as u64 * 32 + (32 << 20)).next_multiple_of(1 << 20) + bytes;
    let replay = Ctx::new().with_memory_limit(replay_bytes);
    let retained = Artifact::from_json(&replay, &json).unwrap();
    assert_eq!(replay.memory().used(), bytes);
    replay.cancel_token().cancel();
    assert_eq!(retained.to_json().unwrap_err().code(), "CANCELLED");
    drop(retained);
    assert_eq!(replay.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(replay_bytes - 1);
    assert!(Artifact::from_json(&short, &json).is_err());
    assert_eq!(short.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        Artifact::build(&cancelled, &source, &plan)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        Artifact::from_json(&cancelled, &json).unwrap_err().code(),
        "CANCELLED"
    );
    assert!(Artifact::from_json(&Ctx::new(), "not JSON").is_err());
    assert!(Artifact::from_json(&Ctx::new(), &" ".repeat(MAX_JSON_BYTES + 1)).is_err());
}

#[test]
fn grouped_native_benchmark_artifact_replays_without_mutating_source_models() {
    let source = Calibration::from_json(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../data/benchmarks/w4-11-calibration.json"
    )))
    .unwrap();
    let mut plan = fixture().1;
    let n = source.reactions.len();
    plan.dataset = "existing native W4-11 residuals; numerical test only".into();
    plan.system_class = "declared W4-11; exchangeability unverified".into();
    plan.training = source.reactions[..n / 4].to_vec();
    plan.calibration = source.reactions[n / 4..3 * n / 4].to_vec();
    plan.validation = source.reactions[3 * n / 4..].to_vec();
    plan.groups = source
        .reactions
        .iter()
        .map(|name| (name.clone(), name.clone()))
        .collect();
    let ctx = Ctx::new();
    let artifact = Artifact::build(&ctx, &source, &plan).unwrap();
    let replay = Artifact::from_json(&ctx, &artifact.to_json().unwrap()).unwrap();
    assert_eq!(replay.source(), &source);
    assert_eq!(replay.models(), artifact.models());
    for (key, fitted) in replay.models() {
        let legacy = &source.models[key];
        let query = estimator::Request {
            method: legacy.method.clone(),
            basis: legacy.basis.clone(),
            quantity: legacy.quantity.clone(),
            system_class: plan.system_class.clone(),
            units: plan.units,
            coverage: plan.coverage,
        };
        let recorded = replay.estimate(&query).unwrap();
        assert_eq!(recorded.record().model_hash, fitted.model_hash);
        assert_eq!(recorded.record().request_hash, fitted.request_hash);
        assert_eq!(
            recorded.prediction().median.to_bits(),
            fitted.median.to_bits()
        );
        assert_eq!(
            recorded.prediction().half_width.to_bits(),
            fitted.half_width.to_bits()
        );
        assert_eq!(fitted.validation.len(), plan.validation.len());
        assert_eq!(
            fitted.covered_count,
            fitted.validation.iter().filter(|v| v.covered).count()
        );
    }
    assert!(
        artifact
            .to_json()
            .unwrap()
            .contains("\"coverage_verified\": false")
    );
}

#[test]
fn bounded_dimensions_and_metadata_are_checked_before_fit() {
    // Each oversized input is invalid further on for another reason as well,
    // so the refusal is read: it must be the bound's own.
    let (source, plan) = fixture();
    let ctx = Ctx::new();
    let mut changed = source.clone();
    changed.reactions = vec!["row".into(); MAX_OBSERVATIONS + 1];
    let message = refusal(Artifact::build(&ctx, &changed, &plan).unwrap_err());
    assert!(message.contains("source/plan dimensions"), "{message}");
    let mut changed = source.clone();
    let model = &source.models["HF/test"];
    changed.models = (0..=MAX_MODELS)
        .map(|i| (format!("HF/basis-{i}"), model.clone()))
        .collect();
    let message = refusal(Artifact::build(&ctx, &changed, &plan).unwrap_err());
    assert!(message.contains("source/plan dimensions"), "{message}");
    let mut changed = plan.clone();
    changed.dataset = "x".repeat(MAX_METADATA + 1);
    let message = refusal(Artifact::build(&ctx, &source, &changed).unwrap_err());
    assert_eq!(message, "invalid split metadata");
    let mut changed = plan;
    changed.validation = vec!["row".into(); MAX_OBSERVATIONS + 1];
    let message = refusal(Artifact::build(&ctx, &source, &changed).unwrap_err());
    assert!(message.contains("source/plan dimensions"), "{message}");
    assert_eq!(ctx.memory().used(), 0);
}

/// `serde_json::to_string` of [`fixture`]'s plan, the artifact identities and
/// the hash of the pretty artifact text, all printed by the code as it stood
/// before `Plan::unit` existed. A plan that does not name a unit must keep them.
const PLAN_BEFORE_UNIT: &str = "{\"schema\":\"split-calibration-plan/1\",\"dataset\":\"native synthetic\",\
\"system_class\":\"declared test class\",\"units\":\"hartree\",\"coverage\":0.75,\
\"training\":[\"r00\",\"r01\",\"r02\",\"r03\"],\
\"calibration\":[\"r04\",\"r05\",\"r06\",\"r07\",\"r08\",\"r09\",\"r10\",\"r11\",\"r12\",\"r13\",\"r14\",\"r15\"],\
\"validation\":[\"r16\",\"r17\",\"r18\",\"r19\",\"r20\",\"r21\",\"r22\",\"r23\"],\
\"groups\":{\"r00\":\"r00\",\"r01\":\"r01\",\"r02\":\"r02\",\"r03\":\"r03\",\"r04\":\"r04\",\"r05\":\"r05\",\
\"r06\":\"r06\",\"r07\":\"r07\",\"r08\":\"r08\",\"r09\":\"r09\",\"r10\":\"r10\",\"r11\":\"r11\",\
\"r12\":\"r12\",\"r13\":\"r13\",\"r14\":\"r14\",\"r15\":\"r15\",\"r16\":\"r16\",\"r17\":\"r17\",\
\"r18\":\"r18\",\"r19\":\"r19\",\"r20\":\"r20\",\"r21\":\"r21\",\"r22\":\"r22\",\"r23\":\"r23\"}}";
const SOURCE_PLAN_HASH_BEFORE_UNIT: &str =
    "a45c7098a547c213820a1a5aad96de2f453c75001b6698a7d4dc03cb06afba0d";
const MODELS_BEFORE_UNIT: [(&str, &str, &str); 2] = [
    (
        "HF/test",
        "d01001372e043b93852dd7398b909da7d02a125203006e82115c35aca38fa2c2",
        "b9401a1ec809f6cd48b3a6aecd60ac5b060d7c0ab77261903d32c4d6bfa9784c",
    ),
    (
        "MP2/test",
        "7b549776731a0bbd9cabd3a22252a2c2b72f2a8c051367ac91ad26889b585ea5",
        "bbf90900d071f78194a07bb2230ebe1b8ddffd5b22c7dd7725584b5f7ceb30c5",
    ),
];
const ARTIFACT_TEXT_BEFORE_UNIT: (usize, &str) = (
    5528,
    "c3eb3fbb34c4e04a844b01fceb721aac4f656d2bac6cd7151141cbad7f500b62",
);

#[test]
fn plans_without_a_unit_keep_their_bytes_hashes_and_observation_level_models() {
    let (source, plan) = fixture();
    assert_eq!(plan.unit, Unit::Observation);
    let text = serde_json::to_string(&plan).unwrap();
    assert_eq!(text, PLAN_BEFORE_UNIT);
    let parsed: Plan = serde_json::from_str(PLAN_BEFORE_UNIT).unwrap();
    assert_eq!(parsed, plan);
    // The default has one spelling, omission: naming it is refused, as any
    // `unit` key was before the field existed, so a plan has one set of bytes.
    let mut value: serde_json::Value = serde_json::from_str(&text).unwrap();
    value["unit"] = "observation".into();
    let refusal = serde_json::from_value::<Plan>(value.clone()).unwrap_err();
    assert!(
        refusal.to_string().contains("declared by omitting `unit`"),
        "{refusal}"
    );
    for unknown in ["cluster", "Group", "Observation", ""] {
        value["unit"] = unknown.into();
        assert!(serde_json::from_value::<Plan>(value.clone()).is_err());
    }
    value["unit"] = serde_json::Value::Null;
    assert!(serde_json::from_value::<Plan>(value).is_err());
    let ctx = Ctx::new();
    let artifact = Artifact::build(&ctx, &source, &plan).unwrap();
    assert_eq!(artifact.source_plan_hash(), SOURCE_PLAN_HASH_BEFORE_UNIT);
    assert_eq!(artifact.models().len(), MODELS_BEFORE_UNIT.len());
    for (key, model_hash, request_hash) in MODELS_BEFORE_UNIT {
        let model = &artifact.models()[key];
        assert_eq!(model.model_hash, model_hash);
        assert_eq!(model.request_hash, request_hash);
        assert_eq!(model.implementation, estimator::split::IMPLEMENTATION);
        assert!(model.groups.is_none());
    }
    // 1024 * 48 residuals + 64 * metadata + 32 MiB, rounded up: funded as before.
    assert_eq!(artifact.retained_bytes(), 33 << 20);
    let json = artifact.to_json().unwrap();
    assert_eq!(json.len(), ARTIFACT_TEXT_BEFORE_UNIT.0);
    assert_eq!(
        content_hash(&json, "baseline-capture").unwrap().to_string(),
        ARTIFACT_TEXT_BEFORE_UNIT.1
    );
    assert!(!json.contains("\"unit\"") && !json.contains("calibration_groups"));
    // The group unit is a different plan, a different estimator and a
    // different identity, even where every group is a singleton.
    let mut grouped = plan;
    grouped.unit = Unit::Group;
    let text = serde_json::to_string(&grouped).unwrap();
    assert_eq!(
        text,
        format!(
            "{},\"unit\":\"group\"}}",
            PLAN_BEFORE_UNIT.strip_suffix('}').unwrap()
        )
    );
    assert_eq!(serde_json::from_str::<Plan>(&text).unwrap(), grouped);
    let other = Artifact::build(&ctx, &source, &grouped).unwrap();
    assert_ne!(other.source_plan_hash(), SOURCE_PLAN_HASH_BEFORE_UNIT);
    for (key, model_hash, request_hash) in MODELS_BEFORE_UNIT {
        let (old, new) = (&artifact.models()[key], &other.models()[key]);
        assert_ne!(new.model_hash, model_hash);
        assert_eq!(new.request_hash, request_hash);
        assert_eq!(new.implementation, estimator::group::IMPLEMENTATION);
        // Singleton groups: the observation-level numbers, bit for bit.
        assert_eq!(new.median.to_bits(), old.median.to_bits());
        assert_eq!(new.half_width.to_bits(), old.half_width.to_bits());
        assert_eq!(new.validation, old.validation);
        let evidence = new.groups.as_ref().unwrap();
        assert_eq!(evidence.calibration_groups, 12);
        assert_eq!(evidence.covered_count, old.covered_count);
        assert_eq!(evidence.validation.len(), old.validation.len());
        for (group, row) in evidence.validation.iter().zip(&old.validation) {
            assert_eq!(group.group, row.observation);
            assert_eq!(group.members, 1);
            assert_eq!(group.score.to_bits(), row.score.to_bits());
            assert_eq!(group.covered, row.covered);
        }
    }
}

#[test]
fn vendored_artifacts_written_before_the_unit_field_replay_unchanged() {
    // Both files were produced by the code before `Plan::unit` existed. The
    // first is the artifact the demonstration bundle carried until its PBE
    // energies were remeasured with libxc's PW_MOD constants (2026-10-26).
    let demonstration: serde_json::Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/split-demonstration-pre-unit-artifact.json"
    )))
    .unwrap();
    let synthetic_text = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/split-calibration-synthetic.json"
    ));
    let synthetic: serde_json::Value = serde_json::from_str(synthetic_text).unwrap();
    let ctx = Ctx::new();
    for (stored, models, hash) in [
        (
            &demonstration,
            3,
            "22e163a143ddd9429eeed5ecfbc14640909c0d1c412147139f45514411a2a73a",
        ),
        (
            &synthetic,
            7,
            "91ebb4b463ed5c5ff6e2caf1fa8cd70dd5768e152f4f2d831e537d3982be8420",
        ),
    ] {
        assert!(stored["plan"].get("unit").is_none());
        assert_eq!(stored["source_plan_hash"], hash);
        let artifact = Artifact::from_json(&ctx, &stored.to_string()).unwrap();
        assert_eq!(artifact.plan().unit, Unit::Observation);
        assert_eq!(artifact.source_plan_hash(), hash);
        assert_eq!(artifact.models().len(), models);
        for (key, model) in artifact.models() {
            assert_eq!(model.implementation, estimator::split::IMPLEMENTATION);
            assert_eq!(stored["models"][key]["model_hash"], model.model_hash);
            assert!(model.groups.is_none());
        }
        let replayed: serde_json::Value =
            serde_json::from_str(&artifact.to_json().unwrap()).unwrap();
        assert_eq!(&replayed, stored);
    }
    // The standalone fixture is the serializer's own text: byte for byte.
    let artifact = Artifact::from_json(&ctx, synthetic_text).unwrap();
    assert_eq!(format!("{}\n", artifact.to_json().unwrap()), synthetic_text);
    drop(artifact);
    assert_eq!(ctx.memory().used(), 0);
}

/// [`fixture`] with HF validation residuals chosen to give every outcome and
/// the given group label for each of the twenty-four observations in order.
fn group_fixture(labels: &[&str; 24]) -> (Calibration, Plan) {
    let (mut source, mut plan) = fixture();
    let mut residuals: Vec<f64> = (0..24).map(f64::from).collect();
    residuals[16..].copy_from_slice(&[0.0, 3.0, 15.0, 1.0, 2.0, 14.0, 13.0, 30.0]);
    source.models.insert(
        "HF/test".into(),
        ErrorModel::fit("HF", "test", "exact fixture", "energy", residuals, 0.75).unwrap(),
    );
    plan.unit = Unit::Group;
    plan.groups = source
        .reactions
        .iter()
        .zip(labels)
        .map(|(name, &label)| (name.clone(), label.to_owned()))
        .collect();
    (source, plan)
}

const PAIRS: [&str; 24] = [
    "p00", "p00", "p01", "p01", "p02", "p02", "p03", "p03", "p04", "p04", "p05", "p05", "p06",
    "p06", "p07", "p07", "p08", "p08", "p09", "p09", "p10", "p10", "p11", "p11",
];

#[test]
fn group_unit_fits_one_score_per_group_and_reports_both_validation_views() {
    use qemicore_common::schema::error_term::{CalibrationStatus, TermKind};
    let (source, plan) = group_fixture(&PAIRS);
    let ctx = Ctx::new();
    let artifact = Artifact::build(&ctx, &source, &plan).unwrap();
    // HF: training [0, 1, 2, 3] -> median 1.5. Calibration residuals 4..=15
    // score 2.5..=13.5; the six pairs keep 3.5, 5.5, 7.5, 9.5, 11.5, 13.5 and
    // rank ceil(0.75 * 7) = 6 selects 13.5. One by one the twelve scores give
    // rank ceil(0.75 * 13) = 10 -> 11.5, the value the tests above assert.
    let hf = &artifact.models()["HF/test"];
    assert_eq!(hf.implementation, estimator::group::IMPLEMENTATION);
    assert_eq!(hf.median.to_bits(), 1.5_f64.to_bits());
    assert_eq!(hf.half_width.to_bits(), 13.5_f64.to_bits());
    // Validation residuals [0, 3 | 15, 1 | 2, 14 | 13, 30] score
    // [1.5, 1.5 | 13.5, 0.5 | 0.5, 12.5 | 11.5, 28.5]: seven of eight
    // observations are covered (13.5 ties the width), three of four pairs.
    let scores: [f64; 8] = [1.5, 1.5, 13.5, 0.5, 0.5, 12.5, 11.5, 28.5];
    assert_eq!(hf.validation.len(), 8);
    for (i, row) in hf.validation.iter().enumerate() {
        assert_eq!(row.observation, format!("r{:02}", i + 16));
        assert_eq!(row.score.to_bits(), scores[i].to_bits());
        assert_eq!(row.covered, i != 7);
    }
    assert_eq!(hf.covered_count, 7);
    assert_eq!(hf.observed_fraction.to_bits(), 0.875_f64.to_bits());
    let evidence = hf.groups.as_ref().unwrap();
    assert_eq!(evidence.calibration_groups, 6);
    assert_eq!(evidence.covered_count, 3);
    assert_eq!(evidence.observed_fraction.to_bits(), 0.75_f64.to_bits());
    let expected: [(&str, f64, bool); 4] = [
        ("p08", 1.5, true),
        ("p09", 13.5, true),
        ("p10", 12.5, true),
        ("p11", 28.5, false),
    ];
    assert_eq!(evidence.validation.len(), expected.len());
    for (group, (label, score, covered)) in evidence.validation.iter().zip(expected) {
        assert_eq!(group.group, label);
        assert_eq!(group.members, 2);
        assert_eq!(group.score.to_bits(), score.to_bits());
        assert_eq!(group.covered, covered);
    }
    // MP2 residuals -2i: median -3, pair scores 7, 11, 15, 19, 23, 27 -> 27;
    // validation scores 29..=43 are all outside.
    let mp2 = &artifact.models()["MP2/test"];
    assert_eq!(mp2.median.to_bits(), (-3.0_f64).to_bits());
    assert_eq!(mp2.half_width.to_bits(), 27.0_f64.to_bits());
    assert_eq!(mp2.covered_count, 0);
    let evidence = mp2.groups.as_ref().unwrap();
    assert_eq!(
        (evidence.calibration_groups, evidence.covered_count),
        (6, 0)
    );
    assert_eq!(evidence.validation[3].score.to_bits(), 43.0_f64.to_bits());
    // Queries, replay and benchmark-only terms go through the same boundary.
    let json = artifact.to_json().unwrap();
    assert!(json.contains("\"unit\": \"group\""));
    assert!(json.contains("\"coverage_verified\": false"));
    let replay = Artifact::from_json(&ctx, &json).unwrap();
    assert_eq!(replay.to_json().unwrap(), json);
    assert_eq!(replay.models(), artifact.models());
    for method in ["HF", "MP2"] {
        let recorded = artifact.estimate(&request(&artifact, method)).unwrap();
        assert_eq!(
            recorded,
            replay.estimate(&request(&replay, method)).unwrap()
        );
        let fitted = &artifact.models()[&Calibration::key(method, "test")];
        assert_eq!(recorded.record().model_hash, fitted.model_hash);
        assert_eq!(recorded.record().request_hash, fitted.request_hash);
        assert_eq!(
            recorded.record().implementation,
            estimator::group::IMPLEMENTATION
        );
        let prediction = recorded.prediction();
        assert_eq!(prediction.half_width.to_bits(), fitted.half_width.to_bits());
        assert_eq!(prediction.sample_count, 6);
        assert!(
            prediction
                .rationale
                .contains("12 held-out observations in 6 declared groups")
        );
        let info = recorded
            .energy_term(TermKind::Method, None)
            .unwrap()
            .calibration
            .unwrap();
        assert_eq!(info.status, CalibrationStatus::BenchmarkOnly);
        assert_eq!(info.sample_count, 6);
    }
    let mut other = request(&artifact, "HF");
    other.coverage = 0.5;
    assert!(artifact.estimate(&other).is_err());
    drop((artifact, replay));
    assert_eq!(ctx.memory().used(), 0);
}

/// A group-level fit recomputed from the raw residuals and the plan alone.
struct Expected {
    median: f64,
    half_width: f64,
    calibration_groups: usize,
    /// Label, member count, largest score and whole-group outcome.
    validation: Vec<(String, usize, f64, bool)>,
}

/// Independent arithmetic for a dyadic coverage `numerator / 4`; `None` when
/// the calibration groups are too few for that rank.
fn brute_force(source: &Calibration, plan: &Plan, key: &str, numerator: usize) -> Option<Expected> {
    let residual = |name: &String| {
        let index = source.reactions.iter().position(|r| r == name).unwrap();
        source.models[key].residuals[index]
    };
    let mut training: Vec<f64> = plan.training.iter().map(&residual).collect();
    training.sort_by(f64::total_cmp);
    let middle = training.len() / 2;
    let median = if training.len() % 2 == 1 {
        training[middle]
    } else {
        training[middle - 1].midpoint(training[middle])
    };
    let largest = |names: &[String]| {
        let mut labels: Vec<&String> = names.iter().map(|name| &plan.groups[name]).collect();
        labels.sort();
        labels.dedup();
        labels
            .into_iter()
            .map(|label| {
                let scores: Vec<f64> = names
                    .iter()
                    .filter(|name| &plan.groups[*name] == label)
                    .map(|name| (residual(name) - median).abs())
                    .collect();
                let worst = scores.iter().copied().fold(0.0_f64, f64::max);
                (label.clone(), scores.len(), worst)
            })
            .collect::<Vec<_>>()
    };
    let calibration = largest(&plan.calibration);
    let mut scores: Vec<f64> = calibration.iter().map(|group| group.2).collect();
    scores.sort_by(f64::total_cmp);
    let rank = (numerator * (scores.len() + 1)).div_ceil(4);
    let half_width = *scores.get(rank - 1)?;
    let validation = largest(&plan.validation)
        .into_iter()
        .map(|(label, members, score)| (label, members, score, score <= half_width))
        .collect();
    Some(Expected {
        median,
        half_width,
        calibration_groups: scores.len(),
        validation,
    })
}

#[test]
fn group_unit_artifacts_match_brute_force_for_unequal_and_singleton_groups() {
    let names: Vec<String> = (0..24).map(|i| format!("solo-{i:02}")).collect();
    let mut singletons = PAIRS;
    for (label, name) in singletons.iter_mut().zip(&names) {
        *label = name;
    }
    let unequal = [
        "t0", "t0", "t0", "t1", // training
        "a", "a", "a", "b", "c", "c", "d", "e", "e", "e", "e", "f", // calibration
        "u", "v", "v", "v", "w", "w", "w", "w", // validation
    ];
    // Three calibration groups of six, five and one: rank 3 of 3 at 3/4.
    let coarse = [
        "t", "t", "t", "t", "a", "a", "a", "a", "a", "a", "b", "b", "b", "b", "b", "c", "v", "v",
        "v", "v", "v", "v", "v", "w",
    ];
    let ctx = Ctx::new();
    let mut fitted = 0;
    for labels in [&PAIRS, &singletons, &unequal, &coarse] {
        for (numerator, coverage) in [(1_usize, 0.25), (2, 0.5), (3, 0.75)] {
            let (source, mut plan) = group_fixture(labels);
            plan.coverage = coverage;
            let artifact = Artifact::build(&ctx, &source, &plan).unwrap();
            for key in ["HF/test", "MP2/test"] {
                let expected = brute_force(&source, &plan, key, numerator).unwrap();
                let model = &artifact.models()[key];
                assert_eq!(model.median.to_bits(), expected.median.to_bits());
                assert_eq!(model.half_width.to_bits(), expected.half_width.to_bits());
                let evidence = model.groups.as_ref().unwrap();
                assert_eq!(evidence.calibration_groups, expected.calibration_groups);
                assert_eq!(evidence.validation.len(), expected.validation.len());
                for (group, reference) in evidence.validation.iter().zip(&expected.validation) {
                    assert_eq!(group.group, reference.0);
                    assert_eq!(group.members, reference.1);
                    assert_eq!(group.score.to_bits(), reference.2.to_bits());
                    assert_eq!(group.covered, reference.3);
                }
                assert_eq!(
                    evidence.covered_count,
                    expected.validation.iter().filter(|group| group.3).count()
                );
                assert_eq!(
                    evidence.validation.iter().map(|g| g.members).sum::<usize>(),
                    plan.validation.len()
                );
                // The per-observation view uses the same width.
                for row in &model.validation {
                    assert_eq!(row.covered, row.score <= expected.half_width);
                }
                fitted += 1;
            }
        }
    }
    assert_eq!(fitted, 4 * 3 * 2);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn too_few_calibration_groups_refuse_what_the_observations_alone_would_support() {
    // Twelve calibration observations in two groups: rank ceil(0.75 * 3) = 3
    // of 2 does not exist. The same plan scored one by one is fine.
    let two = [
        "t", "t", "t", "t", "a", "a", "a", "a", "a", "a", "b", "b", "b", "b", "b", "b", "v", "v",
        "v", "v", "v", "v", "v", "w",
    ];
    let (source, mut plan) = group_fixture(&two);
    let ctx = Ctx::new();
    let QError::InvalidInput { field, message } =
        Artifact::build(&ctx, &source, &plan).unwrap_err()
    else {
        panic!("expected an invalid-input refusal");
    };
    assert_eq!(field, "error_estimator");
    assert!(message.contains("groups cannot support"), "{message}");
    assert!(brute_force(&source, &plan, "HF/test", 3).is_none());
    plan.coverage = 0.5;
    let artifact = Artifact::build(&ctx, &source, &plan).unwrap();
    assert_eq!(
        artifact.models()["HF/test"]
            .groups
            .as_ref()
            .unwrap()
            .calibration_groups,
        2
    );
    drop(artifact);
    plan.coverage = 0.75;
    plan.unit = Unit::Observation;
    let artifact = Artifact::build(&ctx, &source, &plan).unwrap();
    assert!(artifact.models()["HF/test"].groups.is_none());
    drop(artifact);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn group_unit_replay_rejects_each_changed_unit_membership_or_group_evidence() {
    let (source, plan) = group_fixture(&PAIRS);
    let ctx = Ctx::new();
    let artifact = Artifact::build(&ctx, &source, &plan).unwrap();
    let original: serde_json::Value = serde_json::from_str(&artifact.to_json().unwrap()).unwrap();
    assert!(Artifact::from_json(&ctx, &original.to_string()).is_ok());
    for mutation in 0..15 {
        let mut changed = original.clone();
        let groups = &mut changed["models"]["HF/test"]["groups"];
        match mutation {
            0 => groups["calibration_groups"] = 12.into(),
            1 => groups["covered_count"] = 4.into(),
            2 => groups["observed_fraction"] = 1.0.into(),
            3 => groups["validation"][3]["covered"] = true.into(),
            4 => groups["validation"][0]["score"] = 0.0.into(),
            5 => groups["validation"][0]["members"] = 1.into(),
            6 => groups["validation"][0]["group"] = "renamed".into(),
            7 => {
                groups["validation"].as_array_mut().unwrap().pop();
            }
            8 => {
                changed["models"]["HF/test"]
                    .as_object_mut()
                    .unwrap()
                    .remove("groups");
            }
            // Scored one by one this is a different model, not this evidence.
            9 => {
                changed["plan"].as_object_mut().unwrap().remove("unit");
            }
            10 => changed["plan"]["unit"] = "observation".into(),
            11 => changed["plan"]["unit"] = "cluster".into(),
            // Membership within the calibration partition changes the fit.
            12 => changed["plan"]["groups"]["r05"] = "p03".into(),
            13 => changed["plan"]["groups"]["r17"] = "p09".into(),
            _ => changed["models"]["HF/test"]["groups"] = serde_json::Value::Null,
        }
        assert!(
            Artifact::from_json(&ctx, &changed.to_string()).is_err(),
            "mutation {mutation}"
        );
    }
    // An observation-level artifact cannot be relabelled as group-level, nor
    // carry group evidence it did not earn.
    let (source, mut plan) = group_fixture(&PAIRS);
    plan.unit = Unit::Observation;
    let plain = Artifact::build(&ctx, &source, &plan).unwrap();
    let plain_json: serde_json::Value = serde_json::from_str(&plain.to_json().unwrap()).unwrap();
    assert!(plain_json["models"]["HF/test"].get("groups").is_none());
    let mut relabelled = plain_json.clone();
    relabelled["plan"]["unit"] = "group".into();
    assert!(Artifact::from_json(&ctx, &relabelled.to_string()).is_err());
    let mut decorated = plain_json;
    decorated["models"]["HF/test"]["groups"] = original["models"]["HF/test"]["groups"].clone();
    assert!(Artifact::from_json(&ctx, &decorated.to_string()).is_err());
    drop((artifact, plain));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn group_unit_construction_and_queries_are_funded_cancelled_and_refunded() {
    let (source, plan) = group_fixture(&PAIRS);
    let bytes = workspace_bytes(&Ctx::new(), &source, &plan).unwrap();
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        Artifact::build(&short, &source, &plan).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(bytes);
    let artifact = Artifact::build(&ctx, &source, &plan).unwrap();
    assert_eq!(ctx.memory().used(), bytes);
    let query = request(&artifact, "HF");
    let first = artifact.estimate(&query).unwrap();
    assert_eq!(artifact.storage.memory().used(), 0);
    let held = artifact.storage.reserve_memory(1).unwrap();
    assert_eq!(
        artifact.estimate(&query).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    assert_eq!(artifact.estimate(&query).unwrap(), first);
    ctx.cancel_token().cancel();
    assert_eq!(artifact.estimate(&query).unwrap_err().code(), "CANCELLED");
    assert_eq!(artifact.to_json().unwrap_err().code(), "CANCELLED");
    assert_eq!(artifact.storage.memory().used(), 0);
    drop(artifact);
    assert_eq!(ctx.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        Artifact::build(&cancelled, &source, &plan)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(first.prediction().sample_count, 6);
}

fn refusal(error: QError) -> String {
    let QError::InvalidInput { field, message } = error else {
        panic!("expected an invalid-input refusal");
    };
    assert_eq!(field, "split_calibration");
    message
}

#[test]
fn a_named_default_unit_or_a_null_group_report_is_refused_not_read_as_absent() {
    // Either spelling would replay to the same canonical artifact while giving
    // a job that embeds it a second identity, so neither parses. Before the
    // field existed both keys were unknown fields and were refused as well.
    let (source, plan) = fixture();
    let ctx = Ctx::new();
    let artifact = Artifact::build(&ctx, &source, &plan).unwrap();
    let original: serde_json::Value = serde_json::from_str(&artifact.to_json().unwrap()).unwrap();
    assert!(original["plan"].get("unit").is_none());
    assert!(original["models"]["HF/test"].get("groups").is_none());
    assert!(Artifact::from_json(&ctx, &original.to_string()).is_ok());
    let mut named = original.clone();
    named["plan"]["unit"] = "observation".into();
    let message = refusal(Artifact::from_json(&ctx, &named.to_string()).unwrap_err());
    assert!(message.contains("declared by omitting `unit`"), "{message}");
    for key in ["HF/test", "MP2/test"] {
        let mut null = original.clone();
        null["models"][key]["groups"] = serde_json::Value::Null;
        let message = refusal(Artifact::from_json(&ctx, &null.to_string()).unwrap_err());
        assert!(message.contains("invalid artifact JSON"), "{message}");
    }
    let mut null = original;
    null["plan"]["unit"] = serde_json::Value::Null;
    assert!(Artifact::from_json(&ctx, &null.to_string()).is_err());
    // A group-unit artifact has one spelling too.
    let (source, plan) = group_fixture(&PAIRS);
    let grouped = Artifact::build(&ctx, &source, &plan).unwrap();
    let mut null: serde_json::Value = serde_json::from_str(&grouped.to_json().unwrap()).unwrap();
    assert!(Artifact::from_json(&ctx, &null.to_string()).is_ok());
    null["models"]["MP2/test"]["groups"] = serde_json::Value::Null;
    let message = refusal(Artifact::from_json(&ctx, &null.to_string()).unwrap_err());
    assert!(message.contains("invalid artifact JSON"), "{message}");
    drop((artifact, grouped));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn group_unit_labels_with_surrounding_whitespace_are_refused_in_every_partition() {
    // "p05 " beside "p05" would be a seventh calibration group: rank
    // ceil(0.75 * 8) = 6 of 7 instead of 6 of 6, a narrower interval from a
    // typing slip. Under the group unit the label is refused wherever it sits.
    let ctx = Ctx::new();
    let long = "g".repeat(1025);
    for (observation, label) in [
        ("r01", "p00 "),
        ("r11", "p05 "),
        ("r11", " p05"),
        ("r11", "p05\n"),
        ("r11", "\tp05"),
        ("r17", "p08 "),
        ("r23", long.as_str()),
    ] {
        let (source, mut plan) = group_fixture(&PAIRS);
        plan.groups.insert(observation.into(), label.into());
        let message = refusal(Artifact::build(&ctx, &source, &plan).unwrap_err());
        assert!(
            message.contains("leading or trailing whitespace"),
            "{observation}: {message}"
        );
        // One score per observation never counted groups, and still accepts
        // the labels it always accepted.
        plan.unit = Unit::Observation;
        let artifact = Artifact::build(&ctx, &source, &plan).unwrap();
        assert_eq!(
            artifact.models()["HF/test"].half_width.to_bits(),
            11.5_f64.to_bits()
        );
    }
    // Inner spacing and case are part of the label: these are two groups, as
    // declared. r10 and r11 score 8.5 and 9.5 apart instead of 9.5 together,
    // so the seven group scores are 3.5, 5.5, 7.5, 8.5, 9.5, 11.5, 13.5 and
    // rank ceil(0.75 * 8) = 6 selects 11.5.
    for label in ["P03", "p 03"] {
        let (source, mut plan) = group_fixture(&PAIRS);
        plan.groups.insert("r10".into(), label.into());
        let artifact = Artifact::build(&ctx, &source, &plan).unwrap();
        let model = &artifact.models()["HF/test"];
        assert_eq!(model.groups.as_ref().unwrap().calibration_groups, 7);
        assert_eq!(model.half_width.to_bits(), 11.5_f64.to_bits());
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn group_unit_report_allowance_is_funded_beyond_the_observation_unit() {
    // Observation names of 206 bytes and a dataset name of 65 put the metadata
    // at 15112 bytes: 77 fixed, 65 dataset, 3 * 24 * 206 names (source list,
    // partition, group key), 24 * 3 labels and 66 for the two models' text.
    // One score per observation needs 48 * 1024 + 64 * 15112 = 1016320 bytes
    // above the fixed 32 MiB, 32256 short of 33 MiB. The group report adds
    // 2 models * (8 validation * 128 + 15112) = 32272, sixteen bytes over,
    // so the group unit is funded at 34 MiB. One byte less of dataset name
    // (1016256 + 32270 = 1048526) leaves both units at 33 MiB.
    let build = |dataset: usize, unit: Unit| {
        let (mut source, mut plan) = group_fixture(&PAIRS);
        let wide = |name: &String| format!("{name:x>206}");
        source.reactions = source.reactions.iter().map(wide).collect();
        plan.training = plan.training.iter().map(wide).collect();
        plan.calibration = plan.calibration.iter().map(wide).collect();
        plan.validation = plan.validation.iter().map(wide).collect();
        plan.groups = plan
            .groups
            .iter()
            .map(|(name, label)| (wide(name), label.clone()))
            .collect();
        plan.dataset = "d".repeat(dataset);
        plan.unit = unit;
        (source, plan)
    };
    let metadata = |source: &Calibration, plan: &Plan| -> usize {
        let models: usize = source
            .models
            .iter()
            .map(|(key, model)| {
                key.len()
                    + model.method.len()
                    + model.basis.len()
                    + model.reference.len()
                    + model.quantity.len()
            })
            .sum();
        let names = |names: &[String]| names.iter().map(String::len).sum::<usize>();
        let groups: usize = plan.groups.iter().map(|(a, b)| a.len() + b.len()).sum();
        source.engine.len()
            + source.reference.len()
            + source.reference_note.len()
            + plan.dataset.len()
            + plan.system_class.len()
            + names(&source.reactions)
            + names(&plan.training)
            + names(&plan.calibration)
            + names(&plan.validation)
            + groups
            + models
    };
    for (dataset, bytes, observation, group) in [
        (65, 15_112, 33_u64 << 20, 34_u64 << 20),
        (64, 15_111, 33 << 20, 33 << 20),
    ] {
        for (unit, expected) in [(Unit::Observation, observation), (Unit::Group, group)] {
            let (source, plan) = build(dataset, unit);
            assert_eq!(metadata(&source, &plan), bytes);
            let short = Ctx::new().with_memory_limit(expected - 1);
            assert_eq!(
                Artifact::build(&short, &source, &plan).unwrap_err().code(),
                "MEM_EXCEEDED"
            );
            assert_eq!(short.memory().used(), 0);
            let ctx = Ctx::new().with_memory_limit(expected);
            let artifact = Artifact::build(&ctx, &source, &plan).unwrap();
            assert_eq!(artifact.retained_bytes(), expected);
            assert_eq!(ctx.memory().used(), expected);
            // The report the allowance is for: four validation pairs per model.
            for model in artifact.models().values() {
                assert_eq!(
                    model.groups.as_ref().map(|report| report.validation.len()),
                    (unit == Unit::Group).then_some(4)
                );
            }
            drop(artifact);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}
