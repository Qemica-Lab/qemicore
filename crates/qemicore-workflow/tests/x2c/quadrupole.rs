use super::*;
use qemicore_common::schema::{cache::AuditOutcome, x2c::X2cQuadrupole};
use qemicore_workflow::store::{Verification, execute_cached_verified};

fn request(method: &str, finite: bool, direct: bool) -> JobSpec {
    let open = ["X2C-UHF", "X2C-ROHF", "X2C-UKS"].contains(&method);
    let mut value = json!({
        "mol":{"geom":"He 0.1 -0.2 -0.4\nH 0.3 0.1 0.7","charge":if open {2} else {1},"mult":if open {2} else {1}},
        "method":{"method":method,"basis":"STO-3G"},
        "engine":{"max_iterations":256,"fock":if direct {"direct"} else {"dense"}},
        "task":{"prop":"quadrupole"}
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

const METHODS: [&str; 5] = ["X2C-RHF", "X2C-UHF", "X2C-ROHF", "X2C-RKS", "X2C-UKS"];

fn native_radical(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    basis: &BasisSet,
    method: &str,
    direct: bool,
    convention: qemicore_scf::rohf::Convention,
) -> qemicore_props::x2c::QuadrupoleExpectation {
    let settings = x2c::Settings {
        direct,
        max_iterations: 256,
        ..x2c::Settings::default()
    };
    let contract = |h: &qemicore_ints::relativistic::x2c::MolecularHamiltonian<'_>,
                    alpha: &qemicore_tensor::dense::Matrix<f64>,
                    beta: &qemicore_tensor::dense::Matrix<f64>| {
        // Omitting the occupied beta channel must fail the electron-count guard.
        assert!(qemicore_props::x2c::quadrupole(ctx, mol, h, alpha).is_err());
        let density = alpha.axpy(1., beta).unwrap();
        qemicore_props::x2c::quadrupole(ctx, mol, h, &density).unwrap()
    };
    match method {
        "X2C-UHF" => {
            let state = x2c::run_uhf(ctx, mol, basis, settings).unwrap();
            contract(
                &state.hamiltonian,
                &state.alpha().density,
                &state.beta().density,
            )
        }
        "X2C-ROHF" => {
            let state = x2c::run_rohf(ctx, mol, basis, settings, convention).unwrap();
            contract(
                &state.hamiltonian,
                state.density_alpha(),
                state.density_beta(),
            )
        }
        "X2C-UKS" => {
            let state = qemicore_dft::x2c::run(
                ctx,
                mol,
                basis,
                settings,
                qemicore_dft::x2c::Spin::Unrestricted,
                Box::new(qemicore_dft::functional::pbe::Pbe0),
                qemicore_dft::grid::GridSettings::coarse(),
            )
            .unwrap();
            contract(
                &state.state.hamiltonian,
                &state.state.alpha().density,
                &state.state.beta().density,
            )
        }
        _ => unreachable!(),
    }
}

#[test]
fn multielectron_open_shell_jobs_contract_both_occupied_spin_channels() {
    use qemicore_scf::rohf::Convention;
    for (method, convention) in [
        ("X2C-UHF", Convention::Roothaan),
        ("X2C-ROHF", Convention::Roothaan),
        ("X2C-ROHF", Convention::Davidson),
        ("X2C-UKS", Convention::Roothaan),
    ] {
        for direct in [false, true] {
            let mut value = radical();
            value["method"]["method"] = json!(method);
            value["engine"]["fock"] = json!(if direct { "direct" } else { "dense" });
            value["task"] = json!({"prop":"quadrupole"});
            if method == "X2C-ROHF" {
                value["engine"]["rohf_convention"] = json!(match convention {
                    Convention::Roothaan => "roothaan",
                    Convention::Davidson => "davidson",
                });
            }
            if method == "X2C-UKS" {
                value["method"]["functional"] = json!("PBE0");
                value["engine"]["grid"] = json!({"preset":"coarse"});
            }
            let job = spec(&value);
            let ctx = Ctx::new();
            let got = execute(&ctx, &job).unwrap();
            assert_eq!(
                got.status,
                Status::Warn,
                "{method}/{direct}: {:?}",
                got.error
            );
            let x = got.x2c.unwrap();
            let spin = x.spin.unwrap();
            assert_eq!((spin.alpha_electrons, spin.beta_electrons), (4, 3));
            let mol = io::parse(
                &job.mol.geom,
                io::Format::classify(&job.mol.geom).unwrap(),
                0,
                2,
            )
            .unwrap();
            let basis = BasisSet::build("STO-3G", &mol).unwrap();
            let native = native_radical(&ctx, &mol, &basis, method, direct, convention);
            let q = x.quadrupole.unwrap();
            assert_eq!(
                q.moment.au.map(|r| r.map(f64::to_bits)),
                native.quadrupole.traceless_au.map(|r| r.map(f64::to_bits))
            );
            assert_eq!(q.electron_count.to_bits(), native.electron_count.to_bits());
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn all_families_preserve_the_reference_and_report_their_actual_quadrupole() {
    for method in METHODS {
        for finite in [false, true] {
            let mut dense: Option<[[f64; 3]; 3]> = None;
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
                assert!(old_x.quadrupole.is_none());
                assert!(
                    serde_json::to_value(old_x)
                        .unwrap()
                        .get("quadrupole")
                        .is_none()
                );
                assert_ne!(CacheKey::of(&job).unwrap(), CacheKey::of(&energy).unwrap());
                let q = x.quadrupole.as_ref().unwrap();
                assert_eq!(q.convention, "sf-x2c-rkb-second-moment/1");
                assert_eq!(q.interpretation, "fixed-decoupling-expectation");
                assert!((q.electron_count - f64::from(3 - job.mol.charge)).abs() < 1e-7);
                assert!(q.moment.au.iter().flatten().all(|v| v.is_finite()));
                assert!(q.moment.au.iter().flatten().any(|v| v.abs() > 1e-3));
                let trace = q.moment.au[0][0] + q.moment.au[1][1] + q.moment.au[2][2];
                assert!(trace.abs() < 1e-12);
                if let Some(previous) = dense {
                    for (a, b) in q.moment.au.iter().flatten().zip(previous.iter().flatten()) {
                        assert!((a - b).abs() < 1e-8);
                    }
                } else {
                    dense = Some(q.moment.au);
                }
                assert!(x.dipole.is_none() && got.props.is_none());
                assert_eq!(
                    CalcResult::from_json(&got.to_json().unwrap()).unwrap().x2c,
                    got.x2c
                );
                let report = qemicore_common::report::markdown::render(&got).unwrap();
                assert!(report.contains("Picture-changed electric quadrupole"));
                assert!(
                    report.contains("Buckingham")
                        && report.contains("does not bound this quadrupole")
                );
                assert!(!report.contains("no relativistic property or gradient"));
                assert_eq!(ctx.memory().used(), 0);
            }
        }
    }
}

#[test]
fn canonical_identity_and_cold_hot_live_admission_are_explicit() {
    for method in METHODS {
        let job = request(method, false, false);
        let mut alias = job.clone();
        alias.task.prop = "QUADRUPOLE".into();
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
        let held = qemicore_tensor::workspace::Reservation::new(&ctx, 1024 * 1024).unwrap();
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
    }
}

fn units(q: &mut X2cQuadrupole) {
    q.moment.debye_angstrom = qemicore_props::Quadrupole {
        traceless_au: q.moment.au,
        origin: q.moment.origin_bohr,
    }
    .debye_angstrom();
}

#[test]
fn cache_freshness_rejects_structure_but_full_audit_detects_plausible_tampering() {
    let job = request("X2C-RHF", true, false);
    let ctx = Ctx::new();
    let key = CacheKey::of(&job).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let original = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
    let edits: &[fn(&mut X2cQuadrupole)] = &[
        |q| q.convention = "stale".into(),
        |q| q.interpretation = "field-gradient-response".into(),
        |q| q.electron_count += 1.,
        |q| q.moment.origin_bohr[0] += 0.1,
        |q| q.moment.debye_angstrom[0][0] += 0.1,
        |q| {
            q.moment.au[0][1] += 0.1;
            units(q);
        },
        |q| {
            q.moment.au[0][0] += 0.1;
            units(q);
        },
    ];
    for edit in edits {
        let mut corrupt = original.clone();
        edit(corrupt.x2c.as_mut().unwrap().quadrupole.as_mut().unwrap());
        store.record(&key, &corrupt, None).unwrap();
        let fresh = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached);
        assert_eq!(fresh.x2c, original.x2c);
    }
    let mut corrupt = original.clone();
    corrupt.x2c.as_mut().unwrap().quadrupole = None;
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
    let q = corrupt.x2c.as_mut().unwrap().quadrupole.as_mut().unwrap();
    q.moment.au[0][1] += 0.01;
    q.moment.au[1][0] = q.moment.au[0][1];
    units(q);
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
    unsolicited.x2c.as_mut().unwrap().quadrupole = original.x2c.unwrap().quadrupole;
    store
        .record(&CacheKey::of(&energy).unwrap(), &unsolicited, None)
        .unwrap();
    let fresh = execute_cached(&ctx, &energy, Some(&mut store)).unwrap();
    assert!(!fresh.run.cached && fresh.x2c.unwrap().quadrupole.is_none());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn job_matches_native_density_contraction_and_preserves_worker_bits() {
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
    let native =
        qemicore_props::x2c::quadrupole(&reference, &mol, &state.hamiltonian, state.density())
            .unwrap();
    let got = execute(&Ctx::new(), &job)
        .unwrap()
        .x2c
        .unwrap()
        .quadrupole
        .unwrap();
    assert_eq!(
        native.quadrupole.traceless_au.map(|r| r.map(f64::to_bits)),
        got.moment.au.map(|r| r.map(f64::to_bits))
    );
    for method in METHODS {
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
fn property_entry_cancellation_releases_reference_and_preserves_job_identity() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, event: &Progress) {
            if event.stage.ends_with("x2c_quadrupole") && matches!(event.detail, Detail::Enter) {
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
    assert!(got.x2c.unwrap().quadrupole.is_none());
    assert_eq!(ctx.memory().used(), 0);
}
