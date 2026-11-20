use super::*;
use qemicore_common::schema::hirshfeld_i::{HirshfeldIResult, HirshfeldISpec};
use std::sync::Arc;

struct CancelIonic {
    ctx: Ctx,
    bytes: u64,
}
impl qemicore_common::ctx::ProgressSink for CancelIonic {
    fn emit(&self, event: &qemicore_common::ctx::Progress) {
        if event.stage.ends_with("hirshfeld-i/ion/evaluate")
            && matches!(event.detail, qemicore_common::ctx::Detail::Enter)
        {
            assert_eq!(self.ctx.memory().used(), self.bytes);
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn ionic_controls_grid_and_actual_basis_quote_survive_retained_resolution() {
    let ctx = Ctx::new();
    let spec = charge_spec("hirshfeld-i");
    let input = crate::interaction::load(&ctx, &spec).unwrap();
    assert_eq!(
        input.spec.task.hirshfeld_i,
        Some(crate::hirshfeld_i::canonical(HirshfeldISpec::default()).unwrap())
    );
    assert_eq!(
        input.hirshfeld_bytes,
        crate::hirshfeld_i::workspace_bytes(
            &ctx,
            &input.mol,
            &input.basis,
            input.resolved.charge_grid.unwrap(),
        )
        .unwrap()
    );
    let mut implicit = spec.clone();
    implicit.task.hirshfeld_i = None;
    implicit.task.charge_grid = None;
    assert_eq!(crate::settings::canonical_spec(&implicit).unwrap(), spec);
    let mut changed = spec.clone();
    changed.task.hirshfeld_i.as_mut().unwrap().mixing = Some(0.5);
    changed = crate::settings::canonical_spec(&changed).unwrap();
    assert_ne!(
        changed.content_hash().unwrap(),
        spec.content_hash().unwrap()
    );
    changed.task.charge_grid =
        Some(serde_json::from_value(serde_json::json!({"preset":"coarse"})).unwrap());
    changed = crate::settings::canonical_spec(&changed).unwrap();
    let coarse = crate::interaction::load(&ctx, &changed).unwrap();
    assert!(coarse.hirshfeld_bytes < input.hirshfeld_bytes);
    let mut plain = spec.clone();
    plain.task.charges = None;
    plain.task.hirshfeld_i = None;
    plain.task.charge_grid = None;
    let plain = crate::interaction::load(&ctx, &plain).unwrap();
    assert_eq!(plain.hirshfeld_bytes, 0);
    assert_eq!(stockholder::model(&plain.spec.task), MODEL);
    assert!(input.bytes > plain.bytes);
    let model = stockholder::model(&spec.task);
    assert!(model.contains("retained-native-ionic-stockholder/1"));
    assert!(model.contains("no additional molecular SCF"));
    assert!(!model.contains("retained-native-neutral-stockholder/1"));
    drop((input, coarse, plain));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn ionic_exact_short_held_live_cancellation_and_named_failure_keep_ownership() {
    let ctx = Ctx::new();
    let spec = charge_spec("hirshfeld-i");
    let input = crate::interaction::load(&ctx, &spec).unwrap();
    let (_, base) = fixture(&ctx);
    let mut result = Box::new(base);
    let props = result.props.as_mut().unwrap();
    let mut failures = Vec::new();
    let mut density = Matrix::zeros(input.basis.n_functions(), input.basis.n_functions());
    let exact = Ctx::new().with_memory_limit(input.hirshfeld_bytes);
    ionic::attach(&exact, &input, &density, props, &mut failures).unwrap();
    assert!(
        matches!(&props.hirshfeld_i, Some(HirshfeldIResult::Computed { data }) if data.converged)
    );
    assert!(failures.is_empty());
    assert_eq!(exact.memory().used(), 0);
    props.hirshfeld_i = None;
    let short = Ctx::new().with_memory_limit(input.hirshfeld_bytes - 1);
    assert_eq!(
        ionic::attach(&short, &input, &density, props, &mut failures)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let held = exact.reserve_memory(1).unwrap();
    assert_eq!(
        ionic::attach(&exact, &input, &density, props, &mut failures)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(exact.memory().used(), 1);
    drop(held);
    let cancelled = exact.clone().with_progress(Arc::new(CancelIonic {
        ctx: exact.clone(),
        bytes: input.hirshfeld_bytes,
    }));
    assert_eq!(
        ionic::attach(&cancelled, &input, &density, props, &mut failures)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(exact.memory().used(), 0);
    assert!(props.hirshfeld_i.is_none() && failures.is_empty());
    density.set(0, 0, f64::NAN);
    ionic::attach(&ctx, &input, &density, props, &mut failures).unwrap();
    assert!(props.hirshfeld_i.is_none());
    assert_eq!(failures.len(), 1);
    assert_eq!(failures[0].property, "hirshfeld-i");
    assert_eq!(failures[0].error.code(), "INVALID_INPUT");
    assert!(ionic::current(&result, &spec, &input.mol, &failures));
    assert!(!ionic::current(&result, &spec, &input.mol, &[]));
    let mut absent = spec.clone();
    absent.task.charges = None;
    assert!(!ionic::current(&result, &absent, &input.mol, &failures));
    drop(input);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn ionic_rebound_records_require_requested_finite_source_and_controls() {
    let ctx = Ctx::new();
    let spec = charge_spec("hirshfeld-i");
    let base = Box::new(crate::execute(&ctx, &spec).unwrap());
    let mol = crate::settings::molecule_of(&spec).unwrap();
    assert!(ionic::current(&base, &spec, &mol, &[]));
    for variant in 0..11 {
        let mut corrupt = base.clone();
        let Some(HirshfeldIResult::Computed { data }) =
            &mut corrupt.props.as_mut().unwrap().hirshfeld_i
        else {
            panic!("ionic result");
        };
        match variant {
            0 => data.charges.clear(),
            1 => data.method = "neutral".into(),
            2 => data.geometry_hash = "0".repeat(64),
            3 => data.points = usize::MAX,
            4 => data.references.clear(),
            5 => data.mixing = 0.5,
            6 => data.grid.radial = Some(1),
            7 => data.expected_electrons += 1.0,
            8 => data.references[0].multiplicity += 1,
            9 => corrupt.props.as_mut().unwrap().hirshfeld_i = None,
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
        assert!(
            !cache::current(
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
            ),
            "variant {variant}"
        );
    }
    let mut corrupt = base.clone();
    let Some(HirshfeldIResult::Computed { data }) =
        &mut corrupt.props.as_mut().unwrap().hirshfeld_i
    else {
        panic!("ionic result");
    };
    data.promolecule_electrons = f64::NAN;
    assert!(!ionic::current(&corrupt, &spec, &mol, &[]));
    let mut absent = spec.clone();
    absent.task.charges = None;
    assert!(!ionic::current(&base, &absent, &mol, &[]));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn ionic_cycle_limit_keeps_populations_warning_and_no_false_cache_hit() {
    let ctx = Ctx::new();
    let mut spec = charge_spec("hirshfeld-i");
    spec.task.hirshfeld_i = Some(HirshfeldISpec {
        max_iterations: Some(1),
        convergence: Some(1e-16),
        mixing: Some(0.5),
    });
    let spec = crate::settings::canonical_spec(&spec).unwrap();
    let result = Box::new(crate::execute(&ctx, &spec).unwrap());
    let Some(HirshfeldIResult::Computed { data }) = &result.props.as_ref().unwrap().hirshfeld_i
    else {
        panic!("ionic result");
    };
    assert!(!data.converged);
    assert_eq!(data.iterations, 1);
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "HIRSHFELD_I_NOT_CONVERGED")
    );
    assert!(
        result
            .factorization
            .as_ref()
            .unwrap()
            .interaction
            .as_ref()
            .unwrap()
            .properties
            .as_ref()
            .unwrap()
            .failures
            .is_empty()
    );
    let mut store = SqliteStore::in_memory().unwrap();
    store
        .record(&CacheKey::of(&spec).unwrap(), &result, None)
        .unwrap();
    let fresh = execute_cached(&ctx, &spec, Some(&mut store)).unwrap();
    assert!(!fresh.run.cached);
    assert_eq!(fresh.props, result.props);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn rebound_ionic_reference_energy_requires_complete_native_audit() {
    let ctx = Ctx::new();
    let spec = charge_spec("hirshfeld-i");
    let mut corrupt = Box::new(crate::execute(&ctx, &spec).unwrap());
    let Some(HirshfeldIResult::Computed { data }) =
        &mut corrupt.props.as_mut().unwrap().hirshfeld_i
    else {
        panic!("ionic result");
    };
    data.references
        .iter_mut()
        .find(|r| r.electrons > 0)
        .unwrap()
        .energy_hartree += 0.125;
    rebind(&ctx, &mut corrupt);
    let mut store = SqliteStore::in_memory().unwrap();
    store
        .record(&CacheKey::of(&spec).unwrap(), &corrupt, None)
        .unwrap();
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
