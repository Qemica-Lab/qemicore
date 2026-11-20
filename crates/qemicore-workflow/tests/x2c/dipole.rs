use super::*;
use qemicore_common::schema::cache::AuditOutcome;
use qemicore_workflow::store::{Verification, execute_cached_verified};

fn request(method: &str, finite: bool, direct: bool) -> JobSpec {
    let open = ["X2C-UHF", "X2C-ROHF", "X2C-UKS"].contains(&method);
    let mut value = json!({
        "mol":{"geom":"He 0 0 -0.4\nH 0 0 0.7","charge":if open {2} else {1},"mult":if open {2} else {1}},
        "method":{"method":method,"basis":"STO-3G"},
        "engine":{"max_iterations":256,"fock":if direct {"direct"} else {"dense"}},
        "task":{"prop":"dipole"}
    });
    if finite {
        value["method"]["nuclei"] = json!({"model":"gaussian","rms_radii_bohr":[0.1,0.2]});
    }
    if method.ends_with("KS") {
        value["method"]["functional"] = json!("PBE0");
        value["engine"]["grid"] = json!({"preset":"coarse"});
    }
    spec(&value)
}

#[test]
fn all_five_families_keep_energy_identity_and_add_explicit_dipole_metadata() {
    for method in ["X2C-RHF", "X2C-UHF", "X2C-ROHF", "X2C-RKS", "X2C-UKS"] {
        for finite in [false, true] {
            let mut dense: Option<f64> = None;
            for direct in [false, true] {
                let job = request(method, finite, direct);
                let mut energy = job.clone();
                energy.task.prop = "energy".into();
                let ctx = Ctx::new();
                let old = execute(&ctx, &energy).unwrap();
                let got = execute(&ctx, &job).unwrap();
                assert_eq!(got.status, Status::Warn, "{method}: {:?}", got.error);
                assert_eq!(old.status, Status::Warn, "{:?}", old.error);
                assert_eq!(got.energy.total.to_bits(), old.energy.total.to_bits());
                let x = got.x2c.as_ref().unwrap();
                let old_x = old.x2c.as_ref().unwrap();
                assert_eq!(x.hamiltonian_hash, old_x.hamiltonian_hash);
                assert_eq!(x.plan, old_x.plan);
                assert!(old_x.dipole.is_none());
                assert!(serde_json::to_value(old_x).unwrap().get("dipole").is_none());
                assert_ne!(CacheKey::of(&job).unwrap(), CacheKey::of(&energy).unwrap());
                let d = x.dipole.as_ref().unwrap();
                assert_eq!(d.convention, "sf-x2c-rkb-position/1");
                assert_eq!(d.interpretation, "fixed-decoupling-expectation");
                assert!((d.electron_count - f64::from(3 - job.mol.charge)).abs() < 1e-7);
                assert!(d.moment.au.iter().all(|x| x.is_finite()));
                assert!(d.moment.au[0].abs() < 1e-10 && d.moment.au[1].abs() < 1e-10);
                assert!(d.moment.au[2].abs() > 1e-3);
                if let Some(previous) = dense {
                    assert!((d.moment.au[2] - previous).abs() < 1e-8);
                } else {
                    dense = Some(d.moment.au[2]);
                }
                assert!(got.props.is_none());
                assert_eq!(
                    CalcResult::from_json(&got.to_json().unwrap()).unwrap().x2c,
                    got.x2c
                );
                let report = qemicore_common::report::markdown::render(&got).unwrap();
                assert!(report.contains("fixed-decoupling") && report.contains("Picture-changed"));
                assert_eq!(ctx.memory().used(), 0);
            }
        }
    }
}

#[test]
fn dipole_canonical_identity_and_live_admission_are_explicit() {
    for method in ["X2C-RHF", "X2C-UHF", "X2C-ROHF", "X2C-RKS", "X2C-UKS"] {
        let job = request(method, false, false);
        let mut alias = job.clone();
        alias.task.prop = "DIPOLE".into();
        assert_eq!(
            canonical_spec(&job).unwrap(),
            canonical_spec(&alias).unwrap()
        );
        let mut energy = job.clone();
        energy.task.prop = "energy".into();
        let required = plan(&job, u64::MAX).unwrap().memory.required_bytes;
        assert_eq!(
            required - plan(&energy, u64::MAX).unwrap().memory.required_bytes,
            qemicore_props::x2c::WORKSPACE_BYTES
        );
        let ctx = Ctx::new().with_memory_limit(required);
        let mut store = SqliteStore::in_memory().unwrap();
        assert_eq!(
            execute_cached(&ctx, &job, Some(&mut store)).unwrap().status,
            Status::Warn
        );
        assert!(
            execute_cached(&ctx, &job, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        let held = qemicore_tensor::workspace::Reservation::new(
            &ctx,
            qemicore_common::ctx::MemoryBudget::THRESHOLD,
        )
        .unwrap();
        assert_eq!(ctx.memory().used(), held.bytes());
        assert!(held.bytes() > 0);
        assert_eq!(
            execute_cached(&ctx, &job, Some(&mut store))
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        drop(held);
        let low = Ctx::new().with_memory_limit(required - 1);
        assert_eq!(
            execute(&low, &job).unwrap().error.unwrap().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(
            execute_cached(&low, &job, Some(&mut store))
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        ctx.cancel_token().cancel();
        assert_eq!(
            execute_cached(&ctx, &job, Some(&mut store))
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
        assert_eq!(low.memory().used(), 0);
    }
}

#[test]
fn stale_dipole_metadata_refreshes_but_plausible_numeric_tampering_requires_audit() {
    let job = request("X2C-RHF", true, false);
    let ctx = Ctx::new();
    let key = CacheKey::of(&job).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let original = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
    let edits: &[fn(&mut qemicore_common::schema::x2c::X2cDipole)] = &[
        |d| d.convention = "stale".into(),
        |d| d.interpretation = "field-derivative".into(),
        |d| d.electron_count += 1.,
        |d| d.moment.origin_bohr[0] += 0.1,
        |d| d.moment.debye[2] += 0.1,
        |d| d.moment.magnitude_debye += 0.1,
    ];
    for edit in edits {
        let mut corrupt = original.clone();
        edit(corrupt.x2c.as_mut().unwrap().dipole.as_mut().unwrap());
        store.record(&key, &corrupt, None).unwrap();
        let fresh = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached);
        assert_eq!(fresh.x2c, original.x2c);
    }
    let mut corrupt = original.clone();
    corrupt.x2c.as_mut().unwrap().dipole = None;
    store.record(&key, &corrupt, None).unwrap();
    assert!(
        !execute_cached(&ctx, &job, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let checked = execute_cached_verified(&ctx, &job, &mut store, Verification::default()).unwrap();
    assert_eq!(checked.cache_audit.unwrap().outcome, AuditOutcome::Matched);
    let mut corrupt = original.clone();
    let d = corrupt.x2c.as_mut().unwrap().dipole.as_mut().unwrap();
    d.moment.au[2] += 0.01;
    let moment = qemicore_props::Dipole {
        au: d.moment.au,
        origin: d.moment.origin_bohr,
    };
    d.moment.debye = moment.debye();
    d.moment.magnitude_debye = moment.magnitude_debye();
    store.record(&key, &corrupt, None).unwrap();
    assert!(
        execute_cached(&ctx, &job, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let checked = execute_cached_verified(&ctx, &job, &mut store, Verification::default()).unwrap();
    assert_eq!(checked.cache_audit.unwrap().differing_fields, ["/x2c"]);
    assert_eq!(store.lookup(&key).unwrap().unwrap().x2c, corrupt.x2c);
    let mut energy = job;
    energy.task.prop = "energy".into();
    let mut unsolicited = execute(&ctx, &energy).unwrap();
    unsolicited.x2c.as_mut().unwrap().dipole = original.x2c.unwrap().dipole;
    store
        .record(&CacheKey::of(&energy).unwrap(), &unsolicited, None)
        .unwrap();
    let fresh = execute_cached(&ctx, &energy, Some(&mut store)).unwrap();
    assert!(!fresh.run.cached && fresh.x2c.unwrap().dipole.is_none());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn charged_dipoles_translate_and_rotate_with_the_nuclear_origin() {
    for finite in [false, true] {
        let mut job = request("X2C-RHF", finite, false);
        let original = execute(&Ctx::new(), &job)
            .unwrap()
            .x2c
            .unwrap()
            .dipole
            .unwrap();
        // Quarter-turn about y and a translation, including the moving origin.
        job.mol.geom = "He 0.6 -0.3 0.2\nH 1.7 -0.3 0.2".into();
        let moved = execute(&Ctx::new(), &job)
            .unwrap()
            .x2c
            .unwrap()
            .dipole
            .unwrap();
        let expected = [
            original.moment.au[2],
            original.moment.au[1],
            -original.moment.au[0],
        ];
        for (x, y) in moved.moment.au.iter().zip(expected) {
            assert!((x - y).abs() < 2e-9, "{x} vs {y}");
        }
    }
}

#[test]
fn native_density_consumer_matches_job_and_refuses_invalid_inputs() {
    let job = request("X2C-RHF", false, false);
    let mol = io::parse(
        &job.mol.geom,
        io::Format::classify(&job.mol.geom).unwrap(),
        1,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let reference = Ctx::new();
    let state = x2c::run_rhf(&reference, &mol, &basis, x2c::Settings::default()).unwrap();
    let ctx = Ctx::new().with_memory_limit(qemicore_props::x2c::WORKSPACE_BYTES);
    let native =
        qemicore_props::x2c::dipole(&ctx, &mol, &state.hamiltonian, state.density()).unwrap();
    let got = execute(&Ctx::new(), &job)
        .unwrap()
        .x2c
        .unwrap()
        .dipole
        .unwrap();
    assert_eq!(
        native.dipole.au.map(f64::to_bits),
        got.moment.au.map(f64::to_bits)
    );
    let wrong = qemicore_tensor::dense::Matrix::square(basis.n_functions());
    assert!(qemicore_props::x2c::dipole(&ctx, &mol, &state.hamiltonian, &wrong).is_err());
    let mut wrong = state.density().clone();
    wrong.set(0, 1, wrong.get(0, 1) + 0.1);
    assert!(qemicore_props::x2c::dipole(&ctx, &mol, &state.hamiltonian, &wrong).is_err());
    let low = Ctx::new().with_memory_limit(qemicore_props::x2c::WORKSPACE_BYTES - 1);
    assert!(qemicore_props::x2c::dipole(&low, &mol, &state.hamiltonian, state.density()).is_err());
    ctx.cancel_token().cancel();
    assert!(qemicore_props::x2c::dipole(&ctx, &mol, &state.hamiltonian, state.density()).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn dipole_results_are_bitwise_at_one_two_and_eight_threads() {
    for method in ["X2C-RHF", "X2C-UHF", "X2C-ROHF", "X2C-RKS", "X2C-UKS"] {
        let job = request(method, true, false);
        let mut expected = None;
        for threads in [1, 2, 8] {
            let got = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| execute(&Ctx::new(), &job).unwrap());
            assert_eq!(got.status, Status::Warn, "{:?}", got.error);
            let value = (
                got.energy.total.to_bits(),
                serde_json::to_string(&got.x2c).unwrap(),
            );
            if let Some(previous) = &expected {
                assert_eq!(&value, previous);
            } else {
                expected = Some(value);
            }
        }
    }
}

#[test]
fn cancellation_at_property_entry_keeps_identity_and_releases_the_reference() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, event: &Progress) {
            if event.stage.ends_with("x2c_dipole") && matches!(event.detail, Detail::Enter) {
                self.0.cancel_token().cancel();
            }
        }
    }
    let job = request("X2C-RHF", false, false);
    let base = Ctx::new();
    let ctx = base
        .clone()
        .with_progress(std::sync::Arc::new(Cancel(base)));
    let got = execute(&ctx, &job).unwrap();
    assert_eq!(got.status, Status::Fail);
    assert_eq!(got.error.unwrap().code(), "CANCELLED");
    assert_eq!(got.run.id, plan(&job, u64::MAX).unwrap().run_id);
    assert!(got.x2c.unwrap().dipole.is_none());
    assert_eq!(ctx.memory().used(), 0);
}
