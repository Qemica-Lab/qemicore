//! Public scalar X2C Bader jobs: native totals, admission, reports and cache audit.
use qemicore_common::{
    ctx::{Ctx, Detail, Progress, ProgressSink},
    schema::{
        bader::{BaderBlock, BaderResult},
        bader_convergence::{BaderConvergenceSpec, BaderConvergenceStop},
        cache::AuditOutcome,
        job::{JobSpec, NucleiSpec},
        result::{CalcResult, Status},
    },
    units::Length,
};
use qemicore_workflow::{
    execute, plan,
    settings::canonical_spec,
    store::{
        CacheKey, ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
    },
};
use serde_json::json;

const METHODS: [&str; 5] = ["X2C-RHF", "X2C-UHF", "X2C-ROHF", "X2C-RKS", "X2C-UKS"];
fn job(method: &str) -> JobSpec {
    let open = ["X2C-UHF", "X2C-ROHF", "X2C-UKS"].contains(&method);
    let mut value = json!({"mol":{"geom":if open {"Li 0 0 0"} else {"He 0 0 0"}, "mult":if open {2}else{1}},
        "method":{"method":method,"basis":"STO-3G"},
        "engine":{"max_iterations":256},
        "task":{"charges":"bader","bader":{"spacing":0.7,"padding":2.1,"association_radius":0.5}}});
    if method.ends_with("KS") {
        value["method"]["functional"] = json!("PBE0");
        value["engine"]["grid"] = json!({"preset":"coarse"});
    }
    JobSpec::from_json(&value.to_string()).unwrap()
}
fn block(result: &CalcResult) -> &BaderBlock {
    let BaderResult::Computed { data } = &result
        .x2c
        .as_ref()
        .unwrap()
        .bader
        .as_ref()
        .unwrap()
        .populations
    else {
        panic!("computed populations");
    };
    data
}
fn block_mut(result: &mut CalcResult) -> &mut BaderBlock {
    let BaderResult::Computed { data } = &mut result
        .x2c
        .as_mut()
        .unwrap()
        .bader
        .as_mut()
        .unwrap()
        .populations
    else {
        panic!("computed populations");
    };
    data
}
fn convergence(tol: f64) -> BaderConvergenceSpec {
    BaderConvergenceSpec {
        population_tolerance: tol,
        count_tolerance: tol,
        expansion_cells: 1,
        max_rounds: 2,
        consecutive_rounds: 2,
    }
}

#[test]
fn all_families_keep_energy_identity_for_point_gaussian_dense_and_direct() {
    for method in METHODS {
        for finite in [false, true] {
            for direct in [false, true] {
                let mut job = job(method);
                job.engine.fock = Some(if direct { "direct" } else { "dense" }.into());
                if finite {
                    job.method.nuclei = Some(NucleiSpec::Gaussian {
                        rms_radii_bohr: vec![Length::bohr(0.03)],
                    });
                }
                let mut energy = job.clone();
                energy.task.charges = None;
                energy.task.bader = None;
                let ctx = Ctx::new();
                let old = execute(&ctx, &energy).unwrap();
                let got = execute(&ctx, &job).unwrap();
                assert_eq!(
                    got.status,
                    Status::Warn,
                    "{method}/{finite}/{direct}: {:?}",
                    got.error
                );
                assert_eq!(old.status, Status::Warn, "{:?}", old.error);
                assert_eq!(got.energy.total.to_bits(), old.energy.total.to_bits());
                let x = got.x2c.as_ref().unwrap();
                let old_x = old.x2c.as_ref().unwrap();
                assert_eq!(x.plan, old_x.plan);
                assert_eq!(x.hamiltonian_hash, old_x.hamiltonian_hash);
                assert_eq!(x.ks, old_x.ks);
                assert!(serde_json::to_value(old_x).unwrap().get("bader").is_none());
                assert_ne!(CacheKey::of(&job).unwrap(), CacheKey::of(&energy).unwrap());
                assert!(got.props.is_none());
                let data = block(&got);
                assert_eq!(data.density, "sf-x2c-rkb-spin-summed/1");
                assert!(data.spin.is_none() && data.basins.iter().all(|b| b.spin.is_none()));
                assert_eq!(data.expected_electrons.to_bits(), if method.contains("UHF") || method.contains("ROHF") || method.contains("UKS") {3_f64} else {2_f64}.to_bits());
                assert_eq!(
                    CalcResult::from_json(&got.to_json().unwrap()).unwrap().x2c,
                    got.x2c
                );
                let report = qemicore_common::report::markdown::render(&got).unwrap();
                assert!(report.contains("Picture-changed scalar-density populations"));
                assert!(
                    report.contains("does not bound these charges")
                        && report.contains("Raw, unrenormalized")
                );
                assert!(!report.contains("no relativistic property or gradient"));
                assert_eq!(ctx.memory().used(), 0);
            }
        }
    }
}

#[test]
fn occupied_beta_totals_match_native_adapter_and_density_witness() {
    use qemicore_scf::x2c as native;
    for method in METHODS {
        let job = job(method);
        let ctx = Ctx::new();
        let got = execute(&ctx, &job).unwrap();
        assert_eq!(got.status, Status::Warn, "{:?}", got.error);
        let mol = qemicore_mol::io::xyz::parse(&job.mol.geom, 0, job.mol.mult).unwrap();
        let basis = qemicore_basis::BasisSet::build("STO-3G", &mol).unwrap();
        let settings = native::Settings {
            max_iterations: 256,
            ..native::Settings::default()
        };
        let compare = |h: &qemicore_ints::relativistic::x2c::MolecularHamiltonian<'_>,
                       total: &qemicore_tensor::dense::Matrix<f64>| {
            let direct = qemicore_workflow::bader::x2c::charges(
                &ctx,
                &mol,
                h,
                total,
                job.task.bader.unwrap(),
                None,
            )
            .unwrap();
            assert_eq!(block(&got), direct.value());
            let x = got.x2c.as_ref().unwrap();
            let hash = qemicore_common::hash::content_hash(
                &(
                    &x.hamiltonian_hash,
                    total.rows(),
                    total.cols(),
                    total.as_slice(),
                ),
                "x2c-bader-total-density/1",
            )
            .unwrap();
            assert_eq!(x.bader.as_ref().unwrap().density_hash, hash.to_string());
        };
        match method {
            "X2C-RHF" => {
                let state = native::run_rhf(&ctx, &mol, &basis, settings).unwrap();
                compare(&state.hamiltonian, state.density());
            }
            "X2C-UHF" => {
                let state = native::run_uhf(&ctx, &mol, &basis, settings).unwrap();
                compare(
                    &state.hamiltonian,
                    &state
                        .alpha()
                        .density
                        .axpy(1., &state.beta().density)
                        .unwrap(),
                );
            }
            "X2C-ROHF" => {
                let state = native::run_rohf(
                    &ctx,
                    &mol,
                    &basis,
                    settings,
                    qemicore_scf::rohf::Convention::Roothaan,
                )
                .unwrap();
                compare(
                    &state.hamiltonian,
                    &state
                        .density_alpha()
                        .axpy(1., state.density_beta())
                        .unwrap(),
                );
            }
            _ => {
                let state = qemicore_dft::x2c::run(
                    &ctx,
                    &mol,
                    &basis,
                    settings,
                    if method == "X2C-RKS" {
                        qemicore_dft::x2c::Spin::Restricted
                    } else {
                        qemicore_dft::x2c::Spin::Unrestricted
                    },
                    Box::new(qemicore_dft::functional::pbe::Pbe0),
                    qemicore_dft::grid::GridSettings::coarse(),
                )
                .unwrap();
                compare(
                    &state.state.hamiltonian,
                    &state
                        .state
                        .alpha()
                        .density
                        .axpy(1., &state.state.beta().density)
                        .unwrap(),
                );
            }
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn controls_canonicalize_and_coexist_with_electric_and_gradient_requests() {
    let ctx = Ctx::new();
    let mut job = job("X2C-RHF");
    job.task.bader = None;
    let canonical = canonical_spec(&job).unwrap();
    assert!(canonical.task.bader.is_some());
    job.task.charges = Some(" BADER ".into());
    assert_eq!(canonical_spec(&job).unwrap(), canonical);
    let mut oversized = job.clone();
    oversized.task.charges = Some(format!("{}bader", " ".repeat(32)));
    assert!(canonical_spec(&oversized).is_err());
    for prop in ["energy", "dipole", "quadrupole", "gradient"] {
        let mut combined = job.clone();
        combined.task.prop = prop.into();
        combined.task.bader = Some(qemicore_common::schema::bader::BaderSpec {
            spacing: Length::bohr(0.7),
            padding: Length::bohr(2.1),
            association_radius: Length::bohr(0.5),
        });
        let got = execute(&ctx, &combined).unwrap();
        assert_eq!(got.status, Status::Warn, "{prop}: {:?}", got.error);
        assert!(got.x2c.as_ref().unwrap().bader.is_some());
        if prop == "gradient" {
            assert!(got.gradient.is_some());
        }
    }
    for task in [
        json!({"bader":{"spacing":0.5}}),
        json!({"charges":"mulliken"}),
        json!({"charges":"bader","multipoles":{"order":2}}),
    ] {
        let mut value = serde_json::to_value(&job).unwrap();
        value["task"] = task;
        let parsed = JobSpec::from_json(&value.to_string());
        assert!(parsed.is_err() || plan(&parsed.unwrap(), u64::MAX).is_err());
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_short_occupied_and_hot_cache_admission_use_the_full_envelope() {
    for method in METHODS {
        let job = job(method);
        let required = plan(&job, u64::MAX).unwrap().memory.required_bytes;
        let ctx = Ctx::new().with_memory_limit(required);
        let mut store = SqliteStore::in_memory().unwrap();
        let fresh = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
        assert_eq!(fresh.status, Status::Warn, "{:?}", fresh.error);
        assert!(
            execute_cached(&ctx, &job, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        let held = ctx.reserve_memory(1).unwrap();
        assert_eq!(
            execute_cached(&ctx, &job, Some(&mut store))
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        drop(held);
        let short = Ctx::new().with_memory_limit(required - 1);
        assert_eq!(
            execute(&short, &job).unwrap().error.unwrap().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(
            execute_cached(&short, &job, Some(&mut store))
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(ctx.memory().used(), 0);
        assert_eq!(short.memory().used(), 0);
    }
}

#[test]
fn refinement_keeps_real_stops_unresolved_charges_and_full_history() {
    let ctx = Ctx::new();
    for tolerance in [10., 1e-17] {
        let mut job = job("X2C-RHF");
        job.task.bader_convergence = Some(convergence(tolerance));
        let mut store = SqliteStore::in_memory().unwrap();
        let got = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
        assert_eq!(got.status, Status::Warn, "{:?}", got.error);
        let info = block(&got).convergence.as_ref().unwrap();
        assert_eq!(info.history.len(), 2);
        assert_eq!(
            info.stop,
            if tolerance > 1. {
                BaderConvergenceStop::Converged
            } else {
                BaderConvergenceStop::RoundLimit
            }
        );
        assert!(
            info.history
                .iter()
                .flat_map(|r| &r.samples)
                .all(|s| s.spin.is_none() && s.spin_difference.is_none())
        );
        let warm = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
        assert_eq!(warm.run.cached, tolerance > 1.);
        assert_eq!(got.x2c, warm.x2c);
    }
    let mut unresolved = job("X2C-RHF");
    unresolved.task.bader.as_mut().unwrap().association_radius = Length::bohr(1e-8);
    unresolved.task.bader_convergence = Some(convergence(10.));
    let got = execute(&ctx, &unresolved).unwrap();
    assert_eq!(got.status, Status::Warn, "{:?}", got.error);
    assert!(block(&got).charges.iter().all(Option::is_none));
    assert_eq!(
        block(&got).convergence.as_ref().unwrap().stop,
        BaderConvergenceStop::RoundLimit
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn stale_cache_is_recomputed_and_plausible_density_witness_changes_require_audit() {
    let job = job("X2C-RHF");
    let ctx = Ctx::new();
    let key = CacheKey::of(&job).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    let original = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
    let edits: &[fn(&mut CalcResult)] = &[
        |r| r.x2c.as_mut().unwrap().bader = None,
        |r| r.x2c.as_mut().unwrap().bader.as_mut().unwrap().convention = "ordinary".into(),
        |r| {
            r.x2c
                .as_mut()
                .unwrap()
                .bader
                .as_mut()
                .unwrap()
                .interpretation = "physical-spin".into();
        },
        |r| r.x2c.as_mut().unwrap().bader.as_mut().unwrap().density_hash = "missing".into(),
        |r| block_mut(r).density = "scf-spin-summed".into(),
        |r| block_mut(r).geometry_hash = "wrong".into(),
        |r| block_mut(r).spin = Some(vec![Some(0.)]),
        |r| block_mut(r).basins[0].population += 0.1,
        |r| block_mut(r).origin_bohr[0] += 0.1,
    ];
    for edit in edits {
        let mut corrupt = original.clone();
        edit(&mut corrupt);
        store.record(&key, &corrupt, None).unwrap();
        let got = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
        assert!(!got.run.cached);
        assert_eq!(got.x2c, original.x2c);
    }
    let audited = execute_cached_verified(&ctx, &job, &mut store, Verification::default()).unwrap();
    assert_eq!(audited.cache_audit.unwrap().outcome, AuditOutcome::Matched);
    let mut plausible = original.clone();
    plausible
        .x2c
        .as_mut()
        .unwrap()
        .bader
        .as_mut()
        .unwrap()
        .density_hash = "a".repeat(64);
    store.record(&key, &plausible, None).unwrap();
    assert!(
        execute_cached(&ctx, &job, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let audited = execute_cached_verified(&ctx, &job, &mut store, Verification::default()).unwrap();
    let audit = audited.cache_audit.unwrap();
    assert_eq!(audit.outcome, AuditOutcome::Mismatch);
    assert_eq!(audit.differing_fields, ["/x2c"]);
    let mut plausible = original.clone();
    block_mut(&mut plausible).basins[0].volume_bohr3 += 0.1;
    store.record(&key, &plausible, None).unwrap();
    assert!(
        execute_cached(&ctx, &job, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let audited = execute_cached_verified(&ctx, &job, &mut store, Verification::default()).unwrap();
    assert_eq!(audited.cache_audit.unwrap().outcome, AuditOutcome::Mismatch);
    assert_eq!(store.lookup(&key).unwrap().unwrap().x2c, plausible.x2c);
    let mut oversized = original.clone();
    oversized
        .x2c
        .as_mut()
        .unwrap()
        .bader
        .as_mut()
        .unwrap()
        .interpretation = "x".repeat(8 << 20);
    store.record(&key, &oversized, None).unwrap();
    let got = execute_cached(&ctx, &job, Some(&mut store)).unwrap();
    assert!(!got.run.cached);
    assert_eq!(got.x2c, original.x2c);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn stage_entry_and_exit_cancellation_never_publish_bader_output() {
    struct Cancel {
        ctx: Ctx,
        exit: bool,
    }
    impl ProgressSink for Cancel {
        fn emit(&self, event: &Progress) {
            if event.stage.ends_with("x2c_bader")
                && if self.exit {
                    matches!(event.detail, Detail::Leave { .. })
                } else {
                    matches!(event.detail, Detail::Enter)
                }
            {
                self.ctx.cancel_token().cancel();
            }
        }
    }
    for exit in [false, true] {
        let base = Ctx::new();
        let ctx = base
            .clone()
            .with_progress(std::sync::Arc::new(Cancel { ctx: base, exit }));
        let got = execute(&ctx, &job("X2C-RHF")).unwrap();
        assert_eq!(got.status, Status::Fail);
        assert_eq!(got.error.unwrap().code(), "CANCELLED");
        assert!(got.x2c.unwrap().bader.is_none());
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn unrequested_and_corrupt_refinement_records_are_not_reused() {
    let ctx = Ctx::new();
    let mut requested = job("X2C-RHF");
    requested.task.bader_convergence = Some(convergence(10.));
    let mut store = SqliteStore::in_memory().unwrap();
    let fresh = execute_cached(&ctx, &requested, Some(&mut store)).unwrap();
    assert_eq!(fresh.status, Status::Warn, "{:?}", fresh.error);
    let key = CacheKey::of(&requested).unwrap();
    let mut corrupt = fresh.clone();
    block_mut(&mut corrupt)
        .convergence
        .as_mut()
        .unwrap()
        .history[0]
        .samples[1]
        .counts[0] += 1;
    store.record(&key, &corrupt, None).unwrap();
    assert!(
        !execute_cached(&ctx, &requested, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    // A changed raw count within the loose control is still structurally
    // plausible. Only full native replay can attest the actual sampled value.
    let mut plausible = fresh.clone();
    block_mut(&mut plausible)
        .convergence
        .as_mut()
        .unwrap()
        .history[0]
        .samples[1]
        .electron_difference += 0.1;
    store.record(&key, &plausible, None).unwrap();
    assert!(
        execute_cached(&ctx, &requested, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let audited =
        execute_cached_verified(&ctx, &requested, &mut store, Verification::default()).unwrap();
    assert_eq!(audited.cache_audit.unwrap().outcome, AuditOutcome::Mismatch);
    let mut energy = requested.clone();
    energy.task.charges = None;
    energy.task.bader = None;
    energy.task.bader_convergence = None;
    let energy_key = CacheKey::of(&energy).unwrap();
    let mut legacy = execute_cached(&ctx, &energy, Some(&mut store)).unwrap();
    legacy.x2c.as_mut().unwrap().bader = fresh.x2c.unwrap().bader;
    store.record(&energy_key, &legacy, None).unwrap();
    let got = execute_cached(&ctx, &energy, Some(&mut store)).unwrap();
    assert!(!got.run.cached && got.x2c.unwrap().bader.is_none());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn cache_uses_bounded_lookup_and_funds_decoded_storage_before_reading() {
    struct Bounded {
        ctx: Ctx,
        value: Option<CalcResult>,
    }
    impl ResultStore for Bounded {
        fn lookup(&self, _: &CacheKey) -> qemicore_common::Result<Option<CalcResult>> {
            panic!("unbounded lookup must never run");
        }
        fn lookup_bounded(
            &self,
            _: &CacheKey,
            limit: u64,
        ) -> qemicore_common::Result<Option<CalcResult>> {
            assert_eq!(limit, 8 << 20);
            assert!(self.ctx.memory().used() >= 65 * (8 << 20) + (1 << 20));
            Ok(self.value.clone())
        }
        fn record(
            &mut self,
            _: &CacheKey,
            result: &CalcResult,
            _: Option<&std::path::Path>,
        ) -> qemicore_common::Result<()> {
            self.value = Some(result.clone());
            Ok(())
        }
        fn backend(&self) -> &'static str {
            "bounded-test"
        }
    }
    let ctx = Ctx::new();
    let mut store = Bounded {
        ctx: ctx.clone(),
        value: None,
    };
    let job = job("X2C-RHF");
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
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn full_population_provenance_is_worker_identical() {
    for method in METHODS {
        let mut expected = None;
        for workers in [1, 2, 8] {
            let got = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| execute(&Ctx::new(), &job(method)).unwrap());
            assert_eq!(got.status, Status::Warn, "{:?}", got.error);
            let bytes = serde_json::to_vec(&got.x2c).unwrap();
            if let Some(previous) = &expected {
                assert_eq!(&bytes, previous);
            } else {
                expected = Some(bytes);
            }
        }
    }
}
