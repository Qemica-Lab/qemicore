use super::*;

fn spec() -> JobSpec {
    let (mut spec, _) = fixture(&Ctx::new());
    spec.task.localize = Some("boys".into());
    crate::settings::canonical_spec(&spec).unwrap()
}

#[test]
fn localization_workspace_and_occupied_hash_have_explicit_bounds() {
    assert_eq!(
        localization::workspace(usize::MAX, usize::MAX, None).unwrap(),
        0
    );
    assert!(localization::workspace(usize::MAX, 128, Some("boys")).is_err());
    assert!(localization::workspace(128, 128, Some("pipek-mezey")).unwrap() > 32 << 20);
    let ctx = Ctx::new();
    let mut c = Matrix::identity(2);
    let hash = localization::frame_hash(&ctx, &c, 1).unwrap();
    c.set(0, 1, 0.25); // Virtual columns are not starting occupied orbitals.
    assert_eq!(localization::frame_hash(&ctx, &c, 1).unwrap(), hash);
    c.set(0, 0, -1.);
    assert_ne!(localization::frame_hash(&ctx, &c, 1).unwrap(), hash);
    assert!(localization::frame_hash(&ctx, &c, 3).is_err());
    ctx.cancel_token().cancel();
    assert_eq!(
        localization::frame_hash(&ctx, &c, 1).unwrap_err().code(),
        "CANCELLED"
    );
}

#[test]
fn localization_peak_admission_and_named_failures_release_owners() {
    let spec = spec();
    let root = Ctx::new();
    let input = crate::interaction::load(&root, &spec).unwrap();
    let n = input.basis.n_functions();
    let bytes = localization::workspace(n, input.mol.len(), Some("boys")).unwrap();
    let c = Matrix::identity(n);
    let exact = Ctx::new().with_memory_limit(bytes);
    assert!(localization::produce(&exact, &input, &c, 1).is_ok());
    assert_eq!(exact.memory().used(), 0);
    let small = Ctx::new().with_memory_limit(bytes - 1);
    let mut failures = Vec::new();
    assert_eq!(
        diagnostic(
            &small,
            &mut failures,
            "localized",
            localization::produce(&small, &input, &c, 1)
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    assert!(failures.is_empty());
    assert_eq!(small.memory().used(), 0);
    small.cancel_token().cancel();
    assert_eq!(
        localization::produce(&small, &input, &c, 1)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert!(
        diagnostic(
            &exact,
            &mut failures,
            "localized",
            localization::produce(&exact, &input, &c, 0)
        )
        .unwrap()
        .is_none()
    );
    assert_eq!(failures.len(), 1);
    assert_eq!(failures[0].property, "localized");
    let mut nonfinite = c.clone();
    nonfinite.set(0, 0, f64::NAN);
    assert_eq!(
        localization::produce(&exact, &input, &nonfinite, 1)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert_eq!(exact.memory().used(), 0);
}

#[test]
fn rebound_localization_shape_and_convention_corruption_is_not_current() {
    let ctx = Ctx::new();
    let spec = spec();
    let base = Box::new(crate::execute(&ctx, &spec).unwrap());
    for variant in 0..5 {
        let mut corrupt = base.clone();
        let block = corrupt.props.as_mut().unwrap().localized.as_mut().unwrap();
        match variant {
            0 => block.orbitals.clear(),
            1 => block.orbitals[0].populations.clear(),
            2 => block.scheme = "pipek-mezey".into(),
            3 => block.sweeps = 501,
            _ => block.orbitals[0].populations[0] += 1.,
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
}

#[test]
fn self_consistently_rebound_localization_and_frame_require_native_audit() {
    let ctx = Ctx::new();
    let spec = spec();
    for frame in [false, true] {
        let mut corrupt = Box::new(crate::execute(&ctx, &spec).unwrap());
        if frame {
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
                .occupied_orbitals_hash = Some("0".repeat(64));
        } else {
            corrupt
                .props
                .as_mut()
                .unwrap()
                .localized
                .as_mut()
                .unwrap()
                .orbitals[0]
                .centroid_bohr[0] += 0.25;
        }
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
}
