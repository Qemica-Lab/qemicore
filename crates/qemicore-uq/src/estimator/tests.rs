use super::*;
use crate::{Calibration, ErrorModel};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

fn calibration() -> Calibration {
    let model = ErrorModel::fit(
        "HF",
        "test",
        "exact reference",
        "reaction energy",
        (0..20).map(|i| (f64::from(i) - 5.0) * 0.01).collect(),
        0.9,
    )
    .unwrap();
    Calibration {
        schema: crate::calibration::SCHEMA.into(),
        engine: "test-engine".into(),
        reference: "exact reference".into(),
        reference_note: "Synthetic numerical fixture, not a molecular distribution.".into(),
        reactions: (0..20).map(|i| format!("sample-{i}")).collect(),
        models: BTreeMap::from([("HF/test".into(), model)]),
    }
}
fn source(calibration: &Calibration, units: ResidualUnits) -> Source<'_> {
    Source {
        calibration,
        dataset: "synthetic-test",
        engine: "test-engine",
        system_class: "declared-test-class",
        units,
    }
}

#[test]
fn native_default_matches_sample_summary_and_preserves_nominal_coverage_only() {
    let ctx = Ctx::new();
    let cal = calibration();
    let model =
        EmpiricalEstimator::new(&ctx, source(&cal, ResidualUnits::Hartree), "HF", "test").unwrap();
    let recorded = estimate(&ctx, &model, &model.request()).unwrap();
    let old = cal.model("HF", "test").unwrap().error_term();
    let term = recorded.energy_term(TermKind::Method, None).unwrap();
    assert_eq!(term.minus.to_bits(), old.minus.to_bits());
    assert_eq!(term.plus.to_bits(), old.plus.to_bits());
    let info = term.calibration.as_ref().unwrap();
    assert_eq!(info.status, CalibrationStatus::BenchmarkOnly);
    assert_eq!(
        info.estimator.as_ref().unwrap().model_hash,
        model.identity().model_hash
    );
    let mut lower = model.request();
    lower.coverage = 0.8;
    let other = estimate(&ctx, &model, &lower).unwrap();
    assert_ne!(recorded.record().request_hash, other.record().request_hash);
    assert_eq!(
        other.prediction().half_width.to_bits(),
        cal.model("HF", "test")
            .unwrap()
            .at_coverage(0.8)
            .unwrap()
            .half_width
            .to_bits()
    );
    lower.coverage = 0.99;
    assert!(estimate(&ctx, &model, &lower).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn units_require_explicit_scaling_and_never_reinterpret_a_ratio_as_hartree() {
    let cal = calibration();
    let ctx = Ctx::new();
    let energy =
        EmpiricalEstimator::new(&ctx, source(&cal, ResidualUnits::Hartree), "HF", "test").unwrap();
    let ratio = EmpiricalEstimator::new(
        &ctx,
        source(&cal, ResidualUnits::Dimensionless),
        "HF",
        "test",
    )
    .unwrap();
    let energy = estimate(&ctx, &energy, &energy.request()).unwrap();
    let ratio = estimate(&ctx, &ratio, &ratio.request()).unwrap();
    assert_ne!(energy.record().model_hash, ratio.record().model_hash);
    assert!(ratio.energy_term(TermKind::Method, None).is_err());
    assert!(
        energy
            .energy_term(TermKind::Method, Some(Energy::hartree(1.0)))
            .is_err()
    );
    for scale in [-1.0, f64::INFINITY, f64::NAN] {
        assert!(
            ratio
                .energy_term(TermKind::Method, Some(Energy::hartree(scale)))
                .is_err()
        );
    }
    let raw = energy.energy_term(TermKind::Method, None).unwrap();
    let scaled = ratio
        .energy_term(TermKind::Method, Some(Energy::hartree(2.0)))
        .unwrap();
    assert_eq!(scaled.minus.to_bits(), (raw.minus * 2.0).to_bits());
    assert_eq!(scaled.plus.to_bits(), (raw.plus * 2.0).to_bits());
    assert_eq!(
        scaled.calibration.unwrap().estimator.unwrap().scale_hartree,
        Some(2.0)
    );
    let zero = ratio
        .energy_term(TermKind::Method, Some(Energy::hartree(0.0)))
        .unwrap();
    assert_eq!(zero.minus.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn model_validation_refuses_corrupt_summaries_versions_and_sample_identities() {
    for mutation in 0..8 {
        let mut cal = calibration();
        let model = cal.models.get_mut("HF/test").unwrap();
        match mutation {
            0 => model.median += 0.1,
            1 => model.half_width += 0.1,
            2 => model.residuals[0] = f64::NAN,
            3 => model.method = "MP2".into(),
            4 => cal.reactions.pop().map(|_| ()).unwrap(),
            5 => cal.reactions[0] = cal.reactions[1].clone(),
            6 => cal.engine = "old-engine".into(),
            _ => cal.schema = "calibration/future".into(),
        }
        assert!(
            EmpiricalEstimator::new(
                &Ctx::new(),
                source(&cal, ResidualUnits::Hartree),
                "HF",
                "test"
            )
            .is_err(),
            "{mutation}"
        );
    }
}

#[test]
fn requests_are_exact_and_model_provenance_covers_declared_domain_and_samples() {
    let ctx = Ctx::new();
    let cal = calibration();
    let model =
        EmpiricalEstimator::new(&ctx, source(&cal, ResidualUnits::Hartree), "HF", "test").unwrap();
    for mutation in 0..6 {
        let mut request = model.request();
        match mutation {
            0 => request.method = "MP2".into(),
            1 => request.basis = "other".into(),
            2 => request.quantity = "dipole".into(),
            3 => request.system_class = "other".into(),
            4 => request.units = ResidualUnits::Dimensionless,
            _ => request.coverage = f64::NAN,
        }
        assert!(estimate(&ctx, &model, &request).is_err());
    }
    let mut lower = model.request();
    lower.method = "hf".into();
    assert_eq!(
        estimate(&ctx, &model, &lower).unwrap(),
        estimate(&ctx, &model, &model.request()).unwrap()
    );
    let mut changed_source = source(&cal, ResidualUnits::Hartree);
    changed_source.system_class = "another-declared-class";
    let changed = EmpiricalEstimator::new(&ctx, changed_source, "HF", "test").unwrap();
    assert_ne!(changed.identity(), model.identity());
    let mut renamed = cal.clone();
    renamed.reactions[0] = "renamed-observation".into();
    let renamed =
        EmpiricalEstimator::new(&ctx, source(&renamed, ResidualUnits::Hartree), "HF", "test")
            .unwrap();
    assert_ne!(renamed.identity(), model.identity());
}

mod provider {
    use super::*;
    pub(super) struct TestProvider {
        pub identity: Identity,
        pub output: Prediction,
        pub behavior: usize,
        pub calls: AtomicUsize,
    }
    impl ErrorEstimator for TestProvider {
        fn identity(&self) -> &Identity {
            &self.identity
        }
        fn workspace_bytes(&self, _: &Request) -> Result<u64> {
            Ok(1 << 20)
        }
        fn predict(&self, ctx: &Ctx, _: &Request) -> Result<Prediction> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.behavior == 1 {
                ctx.cancel_token().cancel();
            }
            if self.behavior == 2 {
                let _extra = Reservation::new(ctx, (1 << 20) + 1)?;
            }
            Ok(self.output.clone())
        }
    }
}
use provider::TestProvider;

#[test]
fn boundary_owns_admission_cancellation_output_checks_and_provenance() {
    let cal = calibration();
    let model = EmpiricalEstimator::new(
        &Ctx::new(),
        source(&cal, ResidualUnits::Hartree),
        "HF",
        "test",
    )
    .unwrap();
    let prediction = estimate(&Ctx::new(), &model, &model.request())
        .unwrap()
        .prediction;
    let mut provider = TestProvider {
        identity: model.identity().clone(),
        output: prediction,
        behavior: 0,
        calls: AtomicUsize::new(0),
    };
    assert!(
        estimate(
            &Ctx::new().with_memory_limit((2 << 20) - 1),
            &provider,
            &model.request()
        )
        .is_err()
    );
    assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
    let ctx = Ctx::new().with_memory_limit(2 << 20);
    assert!(estimate(&ctx, &provider, &model.request()).is_ok());
    assert_eq!(ctx.memory().used(), 0);
    provider.behavior = 2;
    assert!(estimate(&ctx, &provider, &model.request()).is_err());
    assert_eq!(ctx.memory().used(), 0);
    provider.behavior = 1;
    assert!(estimate(&ctx, &provider, &model.request()).is_err());
    assert!(ctx.cancel_token().is_cancelled());
    assert_eq!(ctx.memory().used(), 0);
    provider.behavior = 0;
    for mutation in 0..5 {
        let mut invalid = provider.output.clone();
        match mutation {
            0 => invalid.request.quantity = "wrong".into(),
            1 => invalid.half_width = -1.0,
            2 => invalid.median = f64::INFINITY,
            3 => invalid.sample_count = 1,
            _ => invalid.dataset.clear(),
        }
        let bad = TestProvider {
            identity: provider.identity.clone(),
            output: invalid,
            behavior: 0,
            calls: AtomicUsize::new(0),
        };
        assert!(estimate(&Ctx::new(), &bad, &model.request()).is_err());
    }
}

#[test]
fn native_admission_and_result_metadata_round_trip() {
    let cal = calibration();
    assert!(
        EmpiricalEstimator::new(
            &Ctx::new().with_memory_limit(0),
            source(&cal, ResidualUnits::Hartree),
            "HF",
            "test"
        )
        .is_err()
    );
    let model = EmpiricalEstimator::new(
        &Ctx::new(),
        source(&cal, ResidualUnits::Hartree),
        "HF",
        "test",
    )
    .unwrap();
    let bytes = rounded(model.workspace_bytes(&model.request()).unwrap()).unwrap() + (1 << 20);
    assert!(
        estimate(
            &Ctx::new().with_memory_limit(bytes - 1),
            &model,
            &model.request()
        )
        .is_err()
    );
    let ctx = Ctx::new().with_memory_limit(bytes);
    let term = estimate(&ctx, &model, &model.request())
        .unwrap()
        .energy_term(TermKind::Method, None)
        .unwrap();
    assert_eq!(ctx.memory().used(), 0);
    let mut value = serde_json::to_value(&term).unwrap();
    value["calibration"]["estimator"]["future_metadata"] = true.into();
    assert_eq!(serde_json::from_value::<ErrorTerm>(value).unwrap(), term);
}
