use super::*;
use qemicore_dft::{
    functional::pbe::Pbe0,
    grid::GridSettings,
    x2c::{self as native, Spin},
};

pub(super) fn request(open: bool) -> Value {
    let mut value = if open { radical() } else { water() };
    value["method"]["method"] = json!(if open { "X2C-UKS" } else { "X2C-RKS" });
    value["method"]["functional"] = json!("PBE0");
    value["engine"] = json!({"max_iterations":256,"grid":{"preset":"coarse"}});
    value
}

#[test]
fn restricted_and_unrestricted_jobs_match_native_grid_states_in_both_fock_modes() {
    for open in [false, true] {
        for direct in [false, true] {
            let ctx = Ctx::new();
            let mut value = request(open);
            value["engine"]["fock"] = json!(if direct { "direct" } else { "dense" });
            let job = spec(&value);
            let got = execute(&ctx, &job).unwrap();
            assert_eq!(got.status, Status::Warn, "{:?}", got.error);
            let mol = io::parse(
                &job.mol.geom,
                io::Format::classify(&job.mol.geom).unwrap(),
                0,
                if open { 2 } else { 1 },
            )
            .unwrap();
            let basis = BasisSet::build("STO-3G", &mol).unwrap();
            let state = native::run(
                &ctx,
                &mol,
                &basis,
                x2c::Settings {
                    direct,
                    max_iterations: 256,
                    ..x2c::Settings::default()
                },
                if open {
                    Spin::Unrestricted
                } else {
                    Spin::Restricted
                },
                Box::new(Pbe0),
                GridSettings::coarse(),
            )
            .unwrap();
            assert_eq!(
                got.energy.total.to_bits(),
                state.state.energy_total().to_bits()
            );
            let metadata = got.x2c.as_ref().unwrap();
            let ks = metadata.ks.as_ref().unwrap();
            assert_eq!(ks.exact_exchange.to_bits(), 0.25_f64.to_bits());
            assert_eq!(ks.grid_points, state.points);
            assert_eq!(
                ks.integrated_electrons.to_bits(),
                state.integrated_electrons.to_bits()
            );
            assert_eq!(ks.xc_energy.to_bits(), state.xc_energy.to_bits());
            assert_eq!(
                ks.alpha_orbital_energies,
                state.state.alpha().orbital_energies
            );
            assert_eq!(
                ks.beta_orbital_energies,
                state.state.beta().orbital_energies
            );
            assert_eq!(
                metadata.spin.as_ref().unwrap().convention,
                "two-component-auxiliary-ks-determinant/1"
            );
            assert!(got.diag.homo.is_none() && got.diag.lumo.is_none());
            assert!(got.unc.total().0.is_nan());
            assert_eq!(
                got.unc
                    .omitted
                    .iter()
                    .filter(|x| *x == native::OMISSION)
                    .count(),
                1
            );
            assert_eq!(
                CalcResult::from_json(&got.to_json().unwrap()).unwrap().x2c,
                got.x2c
            );
            let report = qemicore_common::report::markdown::render(&got).unwrap();
            assert!(
                report.contains("not ionization energies")
                    && report.contains("auxiliary determinant spin")
            );
            drop(state);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn named_lda_gga_and_hybrid_registry_is_available_without_external_resources() {
    for name in ["SVWN", "PW92", "PBE", "PBE0", "B3LYP", "BLYP"] {
        let mut value = request(false);
        value["mol"]["geom"] = json!("He 0 0 0");
        value["method"]["functional"] = json!(name);
        let got = execute(&Ctx::new(), &spec(&value)).unwrap();
        assert_eq!(got.status, Status::Warn, "{name}: {:?}", got.error);
        assert_eq!(got.x2c.unwrap().plan.ks.unwrap().functional, name);
    }
}

#[test]
fn aliases_and_resolved_grid_defaults_share_identity_while_real_controls_do_not() {
    let mut value = request(false);
    value["method"]["functional"] = json!("LDA");
    value["engine"].as_object_mut().unwrap().remove("grid");
    let a = spec(&value);
    let canonical = canonical_spec(&a).unwrap();
    assert_eq!(canonical.method.functional, "SVWN");
    assert_eq!(canonical.engine.grid.as_ref().unwrap().radial, Some(60));
    let mut b = canonical.clone();
    b.method.method = "x2c-rks".into();
    b.method.functional = "lsda".into();
    b.engine.grid = Some(qemicore_common::schema::job::GridSpec {
        preset: Some("MEDIUM".into()),
        ..Default::default()
    });
    b.task.intent = Some("same computation".into());
    assert_eq!(CacheKey::of(&a).unwrap(), CacheKey::of(&b).unwrap());
    assert_eq!(canonical_spec(&b).unwrap(), canonical);
    let planned = plan(&a, u64::MAX).unwrap();
    assert_eq!(
        planned.x2c.as_ref().unwrap().ks.as_ref().unwrap().grid,
        canonical.engine.grid.unwrap()
    );
    for (field, new_value) in [("functional", json!("PBE")), ("method", json!("X2C-UKS"))] {
        let mut changed = value.clone();
        changed["method"][field] = new_value;
        assert_ne!(
            CacheKey::of(&a).unwrap(),
            CacheKey::of(&spec(&changed)).unwrap()
        );
    }
    value["engine"]["grid"] = json!({"preset":"fine","prune":false});
    let fine = plan(&spec(&value), u64::MAX).unwrap();
    assert_ne!(fine.run_id, planned.run_id);
    assert!(fine.memory.required_bytes > planned.memory.required_bytes);
}

#[test]
fn custom_composition_preserves_order_coefficients_and_labels_in_identity() {
    let mut value = request(false);
    value["mol"]["geom"] = json!("He 0 0 0");
    value["method"]
        .as_object_mut()
        .unwrap()
        .remove("functional");
    value["method"]["xc"] = json!({"exact":0.2,"terms":[[0.8,"SLATER"],[0.72,"B88-GRADIENT"],[0.19,"VWN5"],[0.81,"LYP"]]});
    let job = spec(&value);
    let canonical = canonical_spec(&job).unwrap();
    assert_eq!(canonical.method.xc.as_ref().unwrap().label, "custom");
    assert_eq!(canonical.method.xc.as_ref().unwrap().terms[0].1, "slater");
    let got = execute(&Ctx::new(), &job).unwrap();
    assert_eq!(got.status, Status::Warn);
    let original_plan = got.x2c.as_ref().unwrap().plan.ks.as_ref().unwrap();
    let mut named = request(false);
    named["mol"]["geom"] = json!("He 0 0 0");
    named["method"]["functional"] = json!("B3LYP");
    let built_in = execute(&Ctx::new(), &spec(&named)).unwrap();
    assert!((got.energy.total - built_in.energy.total).abs() < 1e-10);
    for mutate in [0, 1, 2] {
        let mut changed = canonical.clone();
        let xc = changed.method.xc.as_mut().unwrap();
        match mutate {
            0 => xc.terms.swap(0, 1),
            1 => xc.terms[0].0 = 0.7,
            _ => xc.label = "named mixture".into(),
        }
        let changed_plan = plan(&changed, u64::MAX).unwrap();
        assert_ne!(changed_plan.run_id, got.run.id);
        assert_ne!(
            changed_plan.x2c.unwrap().ks.unwrap().functional_hash,
            original_plan.functional_hash
        );
    }
}

#[test]
fn grid_memory_ceiling_and_failure_documents_cover_both_spin_treatments() {
    for open in [false, true] {
        let value = request(open);
        let job = spec(&value);
        let planned = plan(&job, u64::MAX).unwrap();
        let ks = planned.x2c.as_ref().unwrap().ks.as_ref().unwrap();
        assert!(ks.max_points > 0 && ks.grid_bytes > 0);
        let ctx = Ctx::new().with_memory_limit(planned.memory.required_bytes);
        let got = execute(&ctx, &job).unwrap();
        assert_eq!(got.status, Status::Warn, "{:?}", got.error);
        assert_eq!(got.run.id, planned.run_id);
        assert_eq!(got.x2c.as_ref().unwrap().plan, planned.x2c.unwrap());
        assert_eq!(ctx.memory().used(), 0);
        let low = Ctx::new().with_memory_limit(planned.memory.required_bytes - 1);
        let refused = execute(&low, &job).unwrap();
        assert_eq!(refused.error.unwrap().code(), "MEM_EXCEEDED");
        assert_eq!(low.memory().used(), 0);
        let mut failed = job;
        failed.engine.max_iterations = Some(1);
        let failure = execute(&ctx, &failed).unwrap();
        assert_eq!(failure.error.unwrap().code(), "SCF_NO_CONV");
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn cache_rejects_corrupt_ks_identity_spectra_grid_spin_and_uncertainty() {
    let ctx = Ctx::new();
    let job = spec(&request(false));
    let key = CacheKey::of(&job).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let fresh = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
    assert_eq!(fresh.status, Status::Warn);
    assert!(
        execute_cached(&ctx, &job, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let corruptions: &[fn(&mut CalcResult)] = &[
        |r| r.x2c.as_mut().unwrap().ks = None,
        |r| r.x2c.as_mut().unwrap().plan.ks = None,
        |r| {
            r.x2c
                .as_mut()
                .unwrap()
                .plan
                .ks
                .as_mut()
                .unwrap()
                .functional_hash = "0".repeat(64);
        },
        |r| {
            r.x2c
                .as_mut()
                .unwrap()
                .plan
                .ks
                .as_mut()
                .unwrap()
                .grid
                .radial = Some(36);
        },
        |r| r.x2c.as_mut().unwrap().ks.as_mut().unwrap().density_model = "four-component".into(),
        |r| r.x2c.as_mut().unwrap().ks.as_mut().unwrap().exact_exchange = 1.0,
        |r| r.x2c.as_mut().unwrap().ks.as_mut().unwrap().grid_points = usize::MAX,
        |r| {
            r.x2c
                .as_mut()
                .unwrap()
                .ks
                .as_mut()
                .unwrap()
                .alpha_orbital_energies
                .reverse();
        },
        |r| {
            r.x2c
                .as_mut()
                .unwrap()
                .ks
                .as_mut()
                .unwrap()
                .beta_orbital_energies
                .clear();
        },
        |r| {
            r.x2c
                .as_mut()
                .unwrap()
                .ks
                .as_mut()
                .unwrap()
                .orbital_energy_interpretation = "koopmans".into();
        },
        |r| r.diag.xc_electrons = Some(0.0),
        |r| r.diag.homo = Some(-0.5),
        |r| r.diag.s_squared = Some(0.05),
        |r| r.unc.omitted.clear(),
    ];
    for corrupt in corruptions {
        let mut stale = fresh.clone();
        corrupt(&mut stale);
        store.record(&key, &stale, None).unwrap();
        let got = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
        assert!(!got.run.cached);
        assert_eq!(got.x2c, fresh.x2c);
    }
    let required = plan(&job, u64::MAX).unwrap().memory.required_bytes;
    assert!(
        execute_cached(
            &Ctx::new().with_memory_limit(required - 1),
            &job,
            Some(&mut store)
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn unsupported_ks_controls_and_unbounded_inputs_are_refused_without_silent_fallback() {
    for changed in [
        json!({"functional":""}),
        json!({"functional":"unknown"}),
        json!({"functional":"PBE","xc":{"exact":0.2}}),
        json!({"xc":{"terms":[[1.0,"missing"]]}}),
    ] {
        let mut value = request(false);
        value["method"]
            .as_object_mut()
            .unwrap()
            .remove("functional");
        for (key, item) in changed.as_object().unwrap() {
            value["method"][key] = item.clone();
        }
        assert!(canonical_spec(&spec(&value)).is_err());
    }
    for engine in [
        json!({"grid":{"radial":91}}),
        json!({"grid":{"angular_degree":43}}),
        json!({"grid":{"angular_degree":4}}),
        json!({"rohf_convention":"davidson"}),
        json!({"fock":"df"}),
    ] {
        let mut value = request(false);
        value["engine"] = engine;
        assert!(canonical_spec(&spec(&value)).is_err());
    }
    for task in [
        json!({"prop":"gradient","step":0.001}),
        json!({"target":"1 kcal/mol"}),
        json!({"charges":"becke"}),
    ] {
        let mut value = request(false);
        value["task"] = task;
        assert!(canonical_spec(&spec(&value)).is_err());
    }
    let mut value = request(false);
    value["method"]
        .as_object_mut()
        .unwrap()
        .remove("functional");
    value["method"]["xc"] = json!({"terms":vec![(1.0,"slater");65]});
    assert!(canonical_spec(&spec(&value)).is_err());
}
