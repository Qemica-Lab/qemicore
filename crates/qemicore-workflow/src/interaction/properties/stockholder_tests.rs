use super::*;
use qemicore_dft::grid::GridSettings;

#[test]
fn actual_atomic_quote_is_carried_without_changing_unrequested_properties() {
    let ctx = Ctx::new();
    let spec = charge_spec("hirshfeld");
    let input = crate::interaction::load(&ctx, &spec).unwrap();
    assert_eq!(
        input.hirshfeld_bytes,
        crate::hirshfeld::native_workspace_bytes(
            &ctx,
            &input.mol,
            &input.basis,
            GridSettings::default(),
        )
        .unwrap()
    );
    assert!(input.hirshfeld_bytes > 1 << 20);
    assert!(
        workspace(
            input.basis.n_functions(),
            &spec.task,
            &input.mol,
            0,
            u64::MAX,
            input.moment_bytes
        )
        .is_err()
    );
    let mut plain = spec.clone();
    plain.task.charges = None;
    let plain = crate::interaction::load(&ctx, &plain).unwrap();
    assert_eq!(plain.hirshfeld_bytes, 0);
    assert_eq!(stockholder::model(&plain.spec.task), MODEL);
    assert!(input.bytes > plain.bytes);
    let model = stockholder::model(&spec.task);
    assert!(model.contains("no additional molecular SCF"));
    assert!(model.contains("Isolated neutral-atom SCFs"));
    assert!(model.contains("sum of nuclear charges"));
    drop(plain);
    drop(input);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn stockholder_admission_and_named_failures_preserve_cleanup() {
    let ctx = Ctx::new();
    let spec = charge_spec("hirshfeld");
    let input = crate::interaction::load(&ctx, &spec).unwrap();
    let (_, base) = fixture(&ctx);
    let mut props = base.props.unwrap();
    let mut density = Matrix::identity(input.basis.n_functions());
    let mut failures = Vec::new();
    let exact = Ctx::new().with_memory_limit(input.hirshfeld_bytes);
    stockholder::attach(&exact, &input, &density, &mut props, &mut failures).unwrap();
    assert!(props.hirshfeld.is_some() && failures.is_empty());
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
    short.cancel_token().cancel();
    assert_eq!(
        stockholder::attach(&short, &input, &density, &mut props, &mut failures)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    density.set(0, 0, f64::NAN);
    stockholder::attach(&exact, &input, &density, &mut props, &mut failures).unwrap();
    assert!(props.hirshfeld.is_none());
    assert_eq!(failures.len(), 1);
    assert_eq!(failures[0].property, "hirshfeld");
    assert_eq!(failures[0].error.code(), "INVALID_INPUT");
    assert!(stockholder::current(
        &props, &spec.task, &input.mol, &failures
    ));
    assert!(!stockholder::current(&props, &spec.task, &input.mol, &[]));
    let mut absent = spec.task.clone();
    absent.charges = None;
    assert!(!stockholder::current(
        &props, &absent, &input.mol, &failures
    ));
    assert_eq!(exact.memory().used(), 0);
}

#[test]
fn rebound_stockholder_shapes_conventions_and_requested_states_are_rejected() {
    let ctx = Ctx::new();
    let spec = charge_spec("hirshfeld");
    let base = Box::new(crate::execute(&ctx, &spec).unwrap());
    for variant in 0..7 {
        let mut corrupt = base.clone();
        let p = corrupt.props.as_mut().unwrap().hirshfeld.as_mut().unwrap();
        match variant {
            0 => p.charges.clear(),
            1 => p.scheme = "cm5".into(),
            2 => p.cm5 = Some(p.charges.clone()),
            3 => p.points = usize::MAX,
            4 => p.points = 0,
            5 => corrupt.props.as_mut().unwrap().hirshfeld = None,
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
    for electron in [true, false] {
        let mut props = base.props.clone().unwrap();
        let p = props.hirshfeld.as_mut().unwrap();
        if electron {
            p.electrons = f64::NAN;
        } else {
            p.promolecule_electrons = f64::INFINITY;
        }
        assert!(!stockholder::current(&props, &spec.task, &mol, &[]));
    }
}

#[test]
fn rebound_scientific_stockholder_payload_requires_and_fails_native_audit() {
    let ctx = Ctx::new();
    let spec = charge_spec("hirshfeld");
    let mut corrupt = Box::new(crate::execute(&ctx, &spec).unwrap());
    let p = corrupt.props.as_mut().unwrap().hirshfeld.as_mut().unwrap();
    p.charges[0] += 0.125;
    p.charges[1] -= 0.125;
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
