use super::*;
use std::sync::Arc;

struct CancelCorrection {
    ctx: Ctx,
    partition_bytes: u64,
    correction_bytes: u64,
}
impl qemicore_common::ctx::ProgressSink for CancelCorrection {
    fn emit(&self, event: &qemicore_common::ctx::Progress) {
        if matches!(event.detail, qemicore_common::ctx::Detail::Enter) {
            if event.stage.ends_with("hirshfeld-native/evaluate") {
                assert_eq!(self.ctx.memory().used(), self.partition_bytes);
            }
            if event.stage.ends_with("cm5-correction") {
                assert_eq!(self.ctx.memory().used(), self.correction_bytes);
                self.ctx.cancel_token().cancel();
            }
        }
    }
}

#[test]
fn cm5_quote_admission_live_correction_cancellation_and_named_failure_release_owners() {
    let ctx = Ctx::new();
    let spec = charge_spec("cm5");
    let input = crate::interaction::load(&ctx, &spec).unwrap();
    let mut neutral = spec.clone();
    neutral.task.charges = Some("hirshfeld".into());
    let neutral = crate::interaction::load(&ctx, &neutral).unwrap();
    assert_eq!(
        input.hirshfeld_bytes,
        neutral.hirshfeld_bytes + stockholder::correction_workspace(input.mol.len()).unwrap()
    );
    assert!(stockholder::correction_workspace(usize::MAX).is_err());
    assert!(!stockholder::model(&neutral.spec.task).contains("retained-native-cm5/1"));
    let (_, base) = fixture(&ctx);
    let mut props = base.props.unwrap();
    let mut failures = Vec::new();
    let mut density = Matrix::identity(input.basis.n_functions());
    let exact = Ctx::new().with_memory_limit(input.hirshfeld_bytes);
    stockholder::attach(&exact, &input, &density, &mut props, &mut failures).unwrap();
    let block = props.hirshfeld.as_ref().unwrap();
    assert_eq!(block.scheme, "cm5");
    assert_eq!(
        block.cm5.as_ref().unwrap(),
        &qemicore_props::cm5::cm5(&input.mol, &block.charges).unwrap()
    );
    assert!(failures.is_empty());
    assert_eq!(exact.memory().used(), 0);
    props.hirshfeld = None;
    let short = Ctx::new().with_memory_limit(input.hirshfeld_bytes - 1);
    assert_eq!(
        stockholder::attach(&short, &input, &density, &mut props, &mut failures)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert!(props.hirshfeld.is_none() && failures.is_empty());
    assert_eq!(short.memory().used(), 0);
    let held = exact.reserve_memory(1).unwrap();
    assert_eq!(
        stockholder::attach(&exact, &input, &density, &mut props, &mut failures)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert!(props.hirshfeld.is_none() && failures.is_empty());
    assert_eq!(exact.memory().used(), 1);
    drop(held);
    let cancelled = exact.clone().with_progress(Arc::new(CancelCorrection {
        ctx: exact.clone(),
        partition_bytes: input.hirshfeld_bytes,
        correction_bytes: stockholder::correction_workspace(input.mol.len()).unwrap(),
    }));
    assert_eq!(
        stockholder::attach(&cancelled, &input, &density, &mut props, &mut failures)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert!(props.hirshfeld.is_none() && failures.is_empty());
    assert_eq!(exact.memory().used(), 0);
    density.set(0, 0, f64::NAN);
    let failed = Ctx::new().with_memory_limit(input.hirshfeld_bytes);
    stockholder::attach(&failed, &input, &density, &mut props, &mut failures).unwrap();
    assert_eq!(failures.len(), 1);
    assert_eq!(failures[0].property, "cm5");
    assert!(props.hirshfeld.is_none());
    assert!(stockholder::current(
        &props, &spec.task, &input.mol, &failures
    ));
    failures[0].property = "hirshfeld".into();
    assert!(!stockholder::current(
        &props, &spec.task, &input.mol, &failures
    ));
    assert_eq!(failed.memory().used(), 0);
    drop(neutral);
    drop(input);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn cm5_cache_requires_the_corrected_vector_and_native_convention() {
    let ctx = Ctx::new();
    let spec = charge_spec("cm5");
    let base = Box::new(crate::execute(&ctx, &spec).unwrap());
    for variant in 0..5 {
        let mut corrupt = base.clone();
        let block = corrupt.props.as_mut().unwrap().hirshfeld.as_mut().unwrap();
        match variant {
            0 => block.cm5 = None,
            1 => block.cm5 = Some(Vec::new()),
            2 => block.scheme = "hirshfeld".into(),
            3 => corrupt.props.as_mut().unwrap().hirshfeld = None,
            _ => {
                corrupt
                    .factorization
                    .as_mut()
                    .unwrap()
                    .interaction
                    .as_mut()
                    .unwrap()
                    .properties
                    .as_mut()
                    .unwrap()
                    .model = MODEL.into();
            }
        }
        rebind(&ctx, &mut corrupt);
        assert!(!cache::current(
            &ctx,
            &corrupt,
            &spec,
            corrupt
                .factorization
                .as_ref()
                .unwrap()
                .interaction
                .as_ref()
                .unwrap()
        ));
    }
    let mol = crate::settings::molecule_of(&spec).unwrap();
    let mut props = base.props.clone().unwrap();
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        props.hirshfeld.as_mut().unwrap().cm5.as_mut().unwrap()[0] = value;
        assert!(!stockholder::current(&props, &spec.task, &mol, &[]));
    }
}

#[test]
fn rebound_cm5_correction_requires_and_fails_complete_native_audit() {
    let ctx = Ctx::new();
    let spec = charge_spec("cm5");
    let mut corrupt = Box::new(crate::execute(&ctx, &spec).unwrap());
    let corrected = corrupt
        .props
        .as_mut()
        .unwrap()
        .hirshfeld
        .as_mut()
        .unwrap()
        .cm5
        .as_mut()
        .unwrap();
    corrected[0] += 0.125;
    corrected[1] -= 0.125;
    rebind(&ctx, &mut corrupt);
    let key = CacheKey::of(&spec).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    store.record(&key, &corrupt, None).unwrap();
    assert!(
        execute_cached(&ctx, &spec, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let audited =
        execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).unwrap();
    assert_eq!(
        audited.cache_audit.unwrap().outcome,
        qemicore_common::schema::cache::AuditOutcome::Mismatch
    );
    assert_eq!(ctx.memory().used(), 0);
}
