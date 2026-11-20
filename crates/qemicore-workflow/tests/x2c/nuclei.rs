use super::*;
use qemicore_common::{
    schema::{job::NucleiSpec, x2c::X2cNuclei},
    units::Length,
};

fn finite(method: &str) -> Value {
    let open = ["X2C-UHF", "X2C-ROHF", "X2C-UKS"].contains(&method);
    let mut value = document();
    value["method"]["method"] = json!(method);
    value["method"]["nuclei"] = json!({"model":"gaussian","rms_radii_bohr":[0.4,0.6]});
    value["mol"]["charge"] = json!(i32::from(open));
    value["mol"]["mult"] = json!(if open { 2 } else { 1 });
    value["engine"] = json!({"max_iterations":256});
    if method.ends_with("KS") {
        value["method"]["functional"] = json!("PBE0");
        value["engine"]["grid"] = json!({"preset":"coarse"});
    }
    value
}

fn model() -> x2c::NuclearModel {
    x2c::NuclearModel::Gaussian(
        x2c::GaussianNuclei::from_rms_radii(&[Length::bohr(0.4), Length::bohr(0.6)]).unwrap(),
    )
}

#[test]
fn finite_campaign_submissions_preserve_explicit_nuclear_identity() {
    for method in ["X2C-RHF", "X2C-RKS"] {
        check_campaign_identity(&finite(method));
    }
}

#[test]
fn finite_jobs_preserve_bounded_property_scope_and_typed_nonconvergence() {
    for task in [
        json!({"prop":"gradient","step":0.001}),
        json!({"prop":"dotriacontapole"}),
        json!({"target":"1 kcal/mol"}),
    ] {
        let mut value = finite("X2C-RHF");
        value["task"] = task;
        let job = spec(&value);
        assert!(plan(&job, u64::MAX).is_err());
        assert!(execute(&Ctx::new(), &job).is_err());
    }
    let mut value = water();
    value["method"]["nuclei"] = json!({"model":"gaussian","rms_radii_bohr":[0.05,0.2,0.3]});
    value["engine"] = json!({"max_iterations":1});
    value["task"] = json!({"prop":"gradient"});
    let job = spec(&value);
    let ctx = Ctx::new();
    let failed = execute(&ctx, &job).unwrap();
    assert_eq!(failed.status, Status::Fail);
    assert_eq!(failed.error.unwrap().code(), "SCF_NO_CONV");
    assert!(failed.gradient.is_none());
    assert_eq!(failed.run.id, plan(&job, u64::MAX).unwrap().run_id);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn finite_jobs_match_native_all_five_solvers_and_consistent_pair_energy() {
    for method in ["X2C-RHF", "X2C-UHF", "X2C-ROHF", "X2C-RKS", "X2C-UKS"] {
        for direct in [false, true] {
            let ctx = Ctx::new();
            let mut value = finite(method);
            value["engine"]["fock"] = json!(if direct { "direct" } else { "dense" });
            let job = spec(&value);
            let planned = plan(&job, u64::MAX).unwrap();
            let got = execute(&ctx, &job).unwrap();
            assert_eq!(got.status, Status::Warn, "{method}: {:?}", got.error);
            let mol = io::parse(
                &job.mol.geom,
                io::Format::classify(&job.mol.geom).unwrap(),
                job.mol.charge,
                job.mol.mult,
            )
            .unwrap();
            let basis = BasisSet::build("STO-3G", &mol).unwrap();
            let settings = x2c::Settings {
                direct,
                max_iterations: 256,
                ..x2c::Settings::default()
            };
            let nuclei = model();
            let expected = match method {
                "X2C-RHF" => x2c::run_rhf_with_nuclei(&ctx, &mol, &basis, settings, &nuclei)
                    .unwrap()
                    .energy_total(),
                "X2C-UHF" => x2c::run_uhf_with_nuclei(&ctx, &mol, &basis, settings, &nuclei)
                    .unwrap()
                    .energy_total(),
                "X2C-ROHF" => x2c::run_rohf_with_nuclei(
                    &ctx,
                    &mol,
                    &basis,
                    settings,
                    qemicore_scf::rohf::Convention::Roothaan,
                    &nuclei,
                )
                .unwrap()
                .energy_total(),
                _ => qemicore_dft::x2c::run_with_nuclei(
                    &ctx,
                    &mol,
                    &basis,
                    settings,
                    if method == "X2C-RKS" {
                        x2c::ks::Spin::Restricted
                    } else {
                        x2c::ks::Spin::Unrestricted
                    },
                    Box::new(qemicore_dft::functional::pbe::Pbe0),
                    qemicore_dft::grid::GridSettings::coarse(),
                    &nuclei,
                )
                .unwrap()
                .state
                .energy_total(),
            };
            assert_eq!(got.energy.total.to_bits(), expected.to_bits());
            let x2c::NuclearModel::Gaussian(nuclei) = nuclei else {
                unreachable!()
            };
            assert_eq!(
                got.energy.nuclear.to_bits(),
                nuclei.repulsion(&ctx, &mol).unwrap().as_hartree().to_bits()
            );
            assert!((got.energy.nuclear - mol.nuclear_repulsion().unwrap()).abs() > 1e-5);
            let metadata = got.x2c.as_ref().unwrap();
            assert_eq!(metadata.nuclear_model, "gaussian");
            assert_eq!(
                serde_json::to_value(&metadata.plan.nuclei).unwrap(),
                serde_json::to_value(&job.method.nuclei).unwrap()
            );
            assert_eq!(planned.x2c.as_ref(), Some(&metadata.plan));
            assert_eq!(planned.run_id, got.run.id);
            assert!(got.unc.total().0.is_nan());
            assert!(got.plan.rationale.contains("Gaussian-nuclear"));
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn explicit_point_is_legacy_identity_but_ordered_finite_radii_change_hashes() {
    let point = spec(&document());
    let mut explicit = point.clone();
    explicit.method.nuclei = Some(NucleiSpec::Point {});
    assert_eq!(
        CacheKey::of(&point).unwrap(),
        CacheKey::of(&explicit).unwrap()
    );
    let canonical = canonical_spec(&explicit).unwrap();
    assert!(canonical.method.nuclei.is_none());
    assert!(
        serde_json::to_value(&canonical).unwrap()["method"]
            .get("nuclei")
            .is_none()
    );
    let ctx = Ctx::new();
    let old = execute(&ctx, &point).unwrap();
    let spelled = execute(&ctx, &explicit).unwrap();
    assert_eq!(old.x2c, spelled.x2c);
    let mut value = finite("X2C-RHF");
    let finite = spec(&value);
    assert_eq!(
        canonical_spec(&finite).unwrap(),
        canonical_spec(&canonical_spec(&finite).unwrap()).unwrap()
    );
    let first = execute(&ctx, &finite).unwrap();
    assert_ne!(first.run.id, old.run.id);
    assert_ne!(
        first.x2c.as_ref().unwrap().hamiltonian_hash,
        old.x2c.as_ref().unwrap().hamiltonian_hash
    );
    value["method"]["nuclei"]["rms_radii_bohr"] = json!([0.6, 0.4]);
    let changed = execute(&ctx, &spec(&value)).unwrap();
    assert_ne!(first.run.id, changed.run.id);
    assert_ne!(
        first.x2c.unwrap().hamiltonian_hash,
        changed.x2c.unwrap().hamiltonian_hash
    );
}

#[test]
fn nuclear_controls_refuse_invalid_radii_counts_and_non_x2c_jobs() {
    for radii in [
        json!([]),
        json!([0.0, 0.1]),
        json!([-1.0, 0.1]),
        json!([1e-9, 0.1]),
        json!([0.1, 1001.0]),
        json!(vec![0.1; 129]),
    ] {
        let mut value = finite("X2C-RHF");
        value["method"]["nuclei"]["rms_radii_bohr"] = radii;
        let job = spec(&value);
        assert_eq!(canonical_spec(&job).unwrap_err().code(), "INVALID_INPUT");
    }
    for method in ["RHF", "UHF", "MP2", "DFT", "EWALD"] {
        let mut value = finite("X2C-RHF");
        value["method"]["method"] = json!(method);
        assert!(canonical_spec(&spec(&value)).is_err());
        assert!(plan(&spec(&value), u64::MAX).is_err());
        assert!(execute(&Ctx::new(), &spec(&value)).is_err());
    }
    for method in ["X2C-RHF", "X2C-UHF", "X2C-ROHF", "X2C-RKS", "X2C-UKS"] {
        let mut value = finite(method);
        value["method"]["nuclei"]["rms_radii_bohr"] = json!([0.4]);
        let job = spec(&value);
        assert_eq!(plan(&job, u64::MAX).unwrap_err().code(), "INVALID_INPUT");
        let ctx = Ctx::new();
        let failed = execute(&ctx, &job).unwrap();
        assert_eq!(failed.status, Status::Fail);
        assert_eq!(failed.error.unwrap().code(), "INVALID_INPUT");
        assert_eq!(
            failed.run.id,
            canonical_spec(&job)
                .unwrap()
                .content_hash()
                .unwrap()
                .short()
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn finite_cache_rejects_missing_altered_radii_labels_and_pair_energy() {
    for method in ["X2C-RHF", "X2C-RKS"] {
        let job = spec(&finite(method));
        let ctx = Ctx::new();
        let key = CacheKey::of(&job).unwrap();
        let fresh = execute(&ctx, &job).unwrap();
        let mut store = SqliteStore::in_memory().unwrap();
        let corruptions: &[fn(&mut CalcResult)] = &[
            |r| r.x2c.as_mut().unwrap().plan.nuclei = None,
            |r| {
                r.x2c.as_mut().unwrap().plan.nuclei = Some(X2cNuclei {
                    model: "point".into(),
                    rms_radii_bohr: vec![],
                });
            },
            |r| {
                r.x2c.as_mut().unwrap().plan.nuclei = Some(X2cNuclei {
                    model: "gaussian".into(),
                    rms_radii_bohr: vec![Length::bohr(0.1); 2],
                });
            },
            |r| r.x2c.as_mut().unwrap().nuclear_model = "point".into(),
            |r| r.energy.nuclear += 0.01,
        ];
        for corrupt in corruptions {
            let mut stale = fresh.clone();
            corrupt(&mut stale);
            store.record(&key, &stale, None).unwrap();
            let got = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
            assert!(!got.run.cached);
            assert_eq!(got.x2c, fresh.x2c);
            assert_eq!(got.energy, fresh.energy);
            assert!(
                execute_cached(&ctx, &job, Some(&mut store))
                    .unwrap()
                    .run
                    .cached
            );
        }
    }
}

#[test]
fn finite_reports_roundtrip_json_toml_and_admission() {
    for method in ["X2C-RHF", "X2C-UKS"] {
        let job = spec(&finite(method));
        assert_eq!(JobSpec::from_toml(&job.to_toml().unwrap()).unwrap(), job);
        let planned = plan(&job, u64::MAX).unwrap();
        let ctx = Ctx::new().with_memory_limit(planned.memory.required_bytes);
        let got = execute(&ctx, &job).unwrap();
        assert_eq!(got.status, Status::Warn, "{:?}", got.error);
        assert_eq!(
            CalcResult::from_json(&got.to_json().unwrap()).unwrap().x2c,
            got.x2c
        );
        let report = qemicore_common::report::markdown::render(&got).unwrap();
        assert!(report.contains("Gaussian RMS charge radii (Bohr, atom order)"));
        assert!(report.contains("excludes nuclear self energies"));
        assert_eq!(ctx.memory().used(), 0);
        let small = Ctx::new().with_memory_limit(planned.memory.required_bytes - 1);
        let refused = execute(&small, &job).unwrap();
        assert_eq!(refused.error.unwrap().code(), "MEM_EXCEEDED");
        assert_eq!(small.memory().used(), 0);
        ctx.cancel_token().cancel();
        let cancelled = execute(&ctx, &job).unwrap();
        assert_eq!(cancelled.error.unwrap().code(), "CANCELLED");
    }
}
