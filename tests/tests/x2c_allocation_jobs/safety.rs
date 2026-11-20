//! Factory scenarios, complete replay, worker bits, unchanged identities and
//! the refusals that keep the new options on the closed-shell route.
use super::{
    CalcResult, Ctx, JobSpec, Status, canonical_spec, execute, job, joint, plan_with_ctx, run,
};
use qemicore_common::schema::{
    factory_optimization as common, heterogeneous_optimization as heterogeneous,
    parallel_factory::Estimate, result::FactoryInfo,
};
use qemicore_resource::{
    Device, SurfaceCode,
    factory::{self, Settings, heterogeneous::optimization as hetero, optimization as opt},
};
use qemicore_workflow::store::{self, CacheKey, ResultStore, SqliteStore, Verification};
use serde_json::{Value, json};

fn example(text: &str) -> JobSpec {
    serde_json::from_str(text).unwrap()
}

/// The standalone full-space cation: no selection, so no enclosed route.
fn full_space(family: &str) -> Value {
    let open = matches!(family, "X2C-UHF" | "X2C-ROHF" | "X2C-UKS");
    let mut v = json!({"mol":{"geom":"He 0.1 -0.2 -0.4\nH 0.3 -0.1 0.4",
            "charge":i32::from(!open),"mult":if open {2} else {1}},
        "method":{"method":family,"basis":"STO-3G"},"task":{"prop":"resource"},
        "engine":{"convergence":1e-12,"max_iterations":256,"fock":"direct"}});
    if family.ends_with("KS") {
        v["method"]["functional"] = json!("SVWN");
        v["engine"]["grid"] = json!({"radial":12,"angular_degree":9,"prune":false});
    }
    v
}

fn with(mut v: Value, key: &str, value: Value) -> JobSpec {
    v["task"]["encoding"][key] = value;
    serde_json::from_value(v).unwrap()
}

fn scenarios(mut v: Value, parallel: u32) -> JobSpec {
    let model = json!({"error_rate":0.0,"injection_error":0.0});
    let e = &mut v["task"]["encoding"];
    e["parallel_factory"] = if parallel == 1 {
        // One factory at every default: the serial scenario's own setting.
        json!({"factories":1})
    } else {
        json!({"factories":parallel,"error_rate":0.0,"injection_error":0.0})
    };
    e["factory_optimization"] = json!({"factories":[1,4],"levels":[1,2],"distances":[3,7],
        "objective":"qubits","model":model});
    e["heterogeneous_optimization"] = json!({"factories":[1,3],"levels":[1,2],
        "distances":[3,5],"data_distances":[3,7],"objective":"expected_seconds","model":model});
    serde_json::from_value(v).unwrap()
}

fn model(m: common::Model, levels: u32, distance: u32) -> (SurfaceCode, Device, Settings) {
    (
        SurfaceCode {
            threshold: m.threshold.unwrap(),
            prefactor: m.prefactor.unwrap(),
        },
        Device {
            error_rate: m.error_rate.unwrap(),
            cycle_seconds: m.cycle_seconds.unwrap(),
        },
        Settings {
            injection_error: m.injection_error.unwrap(),
            target_failure: m.target_failure.unwrap(),
            max_levels: levels,
            max_distance: distance,
            toffoli_steps: m.toffoli_steps.unwrap(),
        },
    )
}

fn objective(o: common::Objective) -> opt::Objective {
    match o {
        common::Objective::Qubits => opt::Objective::Qubits,
        common::Objective::ExpectedSeconds => opt::Objective::ExpectedSeconds,
    }
}

/// Every scenario record replayed by the native model from the canonical
/// controls and the row's own final logical counts.
fn replayed(s: &JobSpec, r: &CalcResult) {
    let e = canonical_spec(s).unwrap().task.encoding.unwrap();
    let plan = r.x2c.as_ref().unwrap().plan.resource.as_ref().unwrap();
    assert_eq!(plan.parallel_factory, e.parallel_factory);
    assert_eq!(plan.factory_optimization, e.factory_optimization);
    assert_eq!(
        plan.heterogeneous_optimization,
        e.heterogeneous_optimization
    );
    let ctx = Ctx::new();
    for row in &r.resource.as_ref().unwrap().encodings {
        let s = e.factory_optimization.unwrap();
        let (code, device, settings) = model(s.model, s.levels[1], s.distances[1]);
        let request = opt::Request {
            code,
            device,
            model: settings,
            logical_qubits: row.logical_qubits,
            toffolis: row.toffolis,
            search: opt::Search {
                factories: s.factories,
                levels: s.levels,
                distances: s.distances,
                objective: objective(s.objective),
                max_qubits: s.max_qubits,
                max_expected_seconds: s.max_expected_seconds,
            },
        };
        let record = row.factory_optimization.as_ref().unwrap();
        assert!(opt::record::replay(&ctx, request, record).unwrap());
        let s: heterogeneous::Spec = e.heterogeneous_optimization.unwrap();
        let (code, device, settings) = model(
            s.model,
            s.levels[1],
            s.distances[1].max(s.data_distances[1]),
        );
        let request = hetero::Request {
            code,
            device,
            model: settings,
            logical_qubits: row.logical_qubits,
            toffolis: row.toffolis,
            search: hetero::Search {
                factories: s.factories,
                levels: s.levels,
                distances: s.distances,
                data_distances: s.data_distances,
                max_candidates: s.max_candidates,
                objective: objective(s.objective),
                max_qubits: s.max_qubits,
                max_expected_seconds: s.max_expected_seconds,
            },
        };
        let record = row.heterogeneous_optimization.as_ref().unwrap();
        assert!(hetero::record::replay(&ctx, request, record).unwrap());
        let s = e.parallel_factory.unwrap();
        let (code, device, settings) = model(
            common::Model {
                injection_error: s.injection_error,
                target_failure: s.target_failure,
                toffoli_steps: s.toffoli_steps,
                error_rate: s.error_rate,
                cycle_seconds: s.cycle_seconds,
                threshold: s.threshold,
                prefactor: s.prefactor,
            },
            s.max_levels.unwrap(),
            s.max_distance.unwrap(),
        );
        let expected = factory::estimate_parallel(
            &ctx,
            code,
            device,
            row.logical_qubits,
            row.toffolis,
            settings,
            s.factories,
        )
        .unwrap();
        assert_eq!(expected, row.parallel_factory.as_ref().unwrap().estimate);
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// Scenarios are extra physical models: nothing scientific moves.
fn unchanged(actual: &CalcResult, base: &CalcResult) {
    assert_eq!(actual.energy, base.energy);
    assert_eq!(actual.diag, base.diag);
    assert_eq!(actual.unc, base.unc);
    let mut resource = actual.resource.clone().unwrap();
    for row in &mut resource.encodings {
        assert!(row.factory.is_some());
        row.parallel_factory = None;
        row.factory_optimization = None;
        row.heterogeneous_optimization = None;
    }
    assert_eq!(Some(&resource), base.resource.as_ref());
    let (mut x, before) = (actual.x2c.clone().unwrap(), base.x2c.as_ref().unwrap());
    let report = &mut x.resource.as_mut().unwrap().report_hash;
    // The metadata binds the report that carries the scenarios.
    assert_eq!(
        *report,
        qemicore_common::hash::content_hash(
            actual.resource.as_ref().unwrap(),
            "x2c-resource-report/1"
        )
        .unwrap()
        .to_string()
    );
    report.clone_from(&before.resource.as_ref().unwrap().report_hash);
    let plan = x.plan.resource.as_mut().unwrap();
    plan.parallel_factory = None;
    plan.factory_optimization = None;
    plan.heterogeneous_optimization = None;
    plan.workspace_bytes = before.plan.resource.as_ref().unwrap().workspace_bytes;
    assert_eq!(&x, before);
}

#[test]
fn factory_scenarios_replay_natively_and_one_factory_is_the_serial_scenario() {
    let bases = [
        full_space("X2C-RHF"),
        full_space("X2C-RKS"),
        serde_json::to_value(job("lih", "X2C-RHF", joint(4.0))).unwrap(),
        // A selected space with the outside-MP2 diagnostic, and one with NEVPT2.
        serde_json::from_str(include_str!(
            "../../../doc/examples/x2c-lih-active-resource.json"
        ))
        .unwrap(),
        serde_json::from_str(include_str!(
            "../../../doc/examples/x2c-lih-nevpt2-resource.json"
        ))
        .unwrap(),
    ];
    for base in bases {
        let before = run(&serde_json::from_value(base.clone()).unwrap());
        for parallel in [1, 2] {
            let s = scenarios(base.clone(), parallel);
            let r = run(&s);
            replayed(&s, &r);
            unchanged(&r, &before);
            if parallel != 1 {
                continue;
            }
            for row in &r.resource.as_ref().unwrap().encodings {
                let Some(FactoryInfo::Estimated { resources: old, .. }) = &row.factory else {
                    panic!("serial scenario unavailable: {:?}", row.factory);
                };
                let Estimate::Estimated { resources: new, .. } =
                    &row.parallel_factory.as_ref().unwrap().estimate
                else {
                    panic!("one default factory must be available where the serial one is");
                };
                assert_eq!(
                    (new.factories, new.levels, new.distance, new.t_states),
                    (1, old.levels, old.distance, old.t_states)
                );
                assert_eq!(
                    (
                        new.data_tiles,
                        new.factory_tiles,
                        new.buffer_tiles,
                        new.total_qubits
                    ),
                    (
                        old.data_tiles,
                        old.factory_tiles,
                        old.buffer_tiles,
                        old.total_qubits
                    )
                );
                for (bound, exact) in [
                    (new.expected_code_cycles, old.expected_code_cycles),
                    (new.expected_seconds, old.expected_seconds),
                    (new.expected_factory_seconds, old.expected_factory_seconds),
                ] {
                    assert_eq!(bound.lower.to_bits(), exact.to_bits());
                    assert_eq!(bound.upper.to_bits(), exact.to_bits());
                }
                assert_eq!(
                    new.expected_raw_states.to_bits(),
                    old.expected_raw_states.to_bits()
                );
                assert_eq!(new.output_error.to_bits(), old.output_error.to_bits());
            }
        }
    }
}

#[test]
fn histories_are_replayed_before_reuse_and_identical_at_one_two_and_eight_workers() {
    let s = scenarios(
        serde_json::to_value(job("lih", "X2C-RHF", joint(4.0))).unwrap(),
        2,
    );
    let planned = plan_with_ctx(&Ctx::new(), &s).unwrap();
    let ctx = Ctx::new().with_memory_limit(planned.memory.required_bytes);
    let mut db = SqliteStore::in_memory().unwrap();
    let key = CacheKey::of(&s).unwrap();
    let clean = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
    assert_eq!(clean.status, Status::Warn, "{:?}", clean.error);
    assert_eq!(clean.run.id, planned.run_id);
    let again = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
    assert!(again.run.cached);
    assert_eq!(again.resource, clean.resource);
    for (path, value) in [
        (
            "/x2c/resource/active_factor_residual/operator_norm_upper_ha",
            json!(0.),
        ),
        (
            "/resource/encodings/0/sf_enclosed_allocation/candidates/0/operator_norm_upper_ha",
            json!(0.),
        ),
        ("/resource/df_enclosed_allocation/prior_bound_ha", json!(0.)),
        (
            "/resource/encodings/2/thc_allocation/history/ranks/0/lambda_ha",
            json!(1.),
        ),
        ("/resource/joint_allocation/selected", json!("thc")),
        (
            "/resource/encodings/1/parallel_factory/controls/factories",
            json!(3),
        ),
    ] {
        let mut v = serde_json::to_value(&clean).unwrap();
        let slot = v.pointer_mut(path).unwrap_or_else(|| panic!("{path}"));
        assert_ne!(*slot, value, "{path}");
        *slot = value;
        let bad: CalcResult = serde_json::from_value(v).unwrap();
        db.record(&key, &bad, None).unwrap();
        let audit =
            store::execute_cached_verified(&ctx, &s, &mut db, Verification::default()).unwrap();
        assert_eq!(
            audit.cache_audit.unwrap().outcome,
            qemicore_common::schema::cache::AuditOutcome::Mismatch,
            "{path}"
        );
        let fresh = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
        assert!(!fresh.run.cached, "{path}");
        assert_eq!(fresh.resource, clean.resource);
        assert_eq!(fresh.x2c, clean.x2c);
        assert_eq!(ctx.memory().used(), 0);
    }
    for workers in [1, 2, 8] {
        let repeated = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| run(&s));
        assert_eq!(repeated.resource, clean.resource, "{workers}");
        assert_eq!(repeated.x2c, clean.x2c, "{workers}");
        assert_eq!(repeated.energy, clean.energy);
    }
    // One byte short of the plan: refused whole, nothing partial published.
    let short = Ctx::new().with_memory_limit(planned.memory.required_bytes - 1);
    let r = execute(&short, &s).unwrap();
    assert_eq!(r.error.unwrap().code(), "MEM_EXCEEDED");
    assert!(r.x2c.is_none() && r.resource.is_none());
    assert_eq!(short.memory().used(), 0);
}

/// Run ids, admission and report hashes recorded from a binary built before
/// these options existed (`qemicore plan` and `qemicore run` on each file).
///
/// The run ids and admissions are still those first recorded. The report
/// hashes were re-recorded at `785942e`, which changed the reports' content
/// and nothing else about these jobs: the surface-code distance is now the
/// smallest odd `d` with tiles × operations × d × p_L within the target
/// (Litinski 2019, Eq. (10), chosen after the published-table
/// survey), so HeH's resource-level distance moves from 11 to 15 and every
/// distance, qubit count, run time and model text with it; and the same
/// commit moves the active-space jobs' orbital quantities at rounding level
/// (LiH's core energy by 1.6e-14 Ha, its occupations by about 1e-16; it also
/// rewrote the integral backend and the direct builds these jobs use, the
/// likely source). The new hashes are the same on 1, 4 and 14 threads, and
/// the commit before it reproduces the old ones.
///
/// Re-recorded again on 2026-11-02 for `bfbcde0`, which moved the integrals
/// to 8-fold packed storage and the transforms onto GEMM. Run ids and
/// admissions are unchanged. The energies are bitwise equal (HeH, OH) or
/// 1.8e-15 Ha apart (the LiH jobs). Every report figure that is not itself
/// near zero agrees to about 1e-11 relative, and only the factor, operator
/// and frame bit hashes differ beyond that. Again the hashes are the same on
/// 1, 4 and 14 threads, and `2166008`, the commit before, reproduces the old
/// ones.
#[test]
fn checked_in_x2c_resource_requests_keep_identity_admission_and_report() {
    for (request, id, bytes, convention, report) in [
        (
            include_str!("../../../doc/examples/x2c-heh-resource.json"),
            "c2548930",
            663_847_168_u64,
            "native-sf-x2c-1e-full-space-resource/1",
            "6ecf2a5c7f6eb6261d7375cbf0e7de2f92c31d0c2cf6ae98ce3bd3d1ff95c401",
        ),
        (
            include_str!("../../../doc/examples/x2c-lih-active-resource.json"),
            "3afddebb",
            700_567_872,
            "native-sf-x2c-1e-restricted-active-resource/1",
            "6630a9c74151813f524b1001ebfa71793e359a8e4180b4ff292d10dce18211d7",
        ),
        (
            include_str!("../../../doc/examples/x2c-lih-enclosed-resource.json"),
            "f550a403",
            721_904_192,
            "native-sf-x2c-1e-restricted-enclosed-resource/1",
            "60c9d73a53df0d4231a870f2f32344d74c374207cafe76ddccb79c1718b90c51",
        ),
        (
            include_str!("../../../doc/examples/x2c-lih-nevpt2-resource.json"),
            "7cccdb39",
            704_121_744,
            "native-sf-x2c-1e-restricted-nevpt2-resource/2",
            "21258d3ef82121b7fb8bc65d52aca3c6fac49bd3e1008ba1bbc64f19f55197fa",
        ),
        (
            include_str!("../../../doc/examples/x2c-oh-rohf-active-resource.json"),
            "fb9ab154",
            700_567_872,
            "native-sf-x2c-1e-rohf-window-active-resource/1",
            "3f8efc3dbeff4c044f489af7c0ea50219ca83a8bd8366facb8e549b723a784ed",
        ),
    ] {
        let spec = example(request);
        let canonical = canonical_spec(&spec).unwrap();
        assert_eq!(canonical.content_hash().unwrap().short(), id);
        let plan = plan_with_ctx(&Ctx::new(), &spec).unwrap();
        assert_eq!(plan.run_id, id);
        assert_eq!(plan.memory.required_bytes, bytes, "{id}");
        let text = serde_json::to_string(&plan).unwrap();
        let r = run(&spec);
        assert_eq!(r.run.id, id);
        let x = r.x2c.as_ref().unwrap();
        assert_eq!(x.plan.resource.as_ref().unwrap().convention, convention);
        let raw = x.resource.as_ref().unwrap();
        assert_eq!(raw.report_hash, report, "{id}");
        assert!(raw.active_factor_residual.is_none());
        let document = r.to_json().unwrap();
        for absent in [
            "sf_allocation",
            "df_allocation",
            "joint_allocation",
            "thc",
            "parallel_factory",
            "factory_optimization",
            "heterogeneous_optimization",
            "active_factor_residual",
            "df_rotation_precision",
        ] {
            assert!(!text.contains(&format!("\"{absent}\":")), "{id} {absent}");
            assert!(
                !document.contains(&format!("\"{absent}\":")),
                "{id} {absent}"
            );
        }
        let resource = r.resource.as_ref().unwrap();
        assert_eq!(resource.encodings.len(), 2);
        for row in &resource.encodings {
            assert!(row.sf_operator_bound.is_none() && row.df_operator_bound.is_none());
            assert!(row.sf_enclosed_allocation.is_none() && row.thc_fit.is_none());
        }
    }
}

fn refused(s: &JobSpec, needle: &str) {
    let error = canonical_spec(s).unwrap_err().to_string();
    assert!(error.contains(needle), "{needle}: {error}");
    assert!(plan_with_ctx(&Ctx::new(), s).is_err());
}

#[test]
fn open_shell_references_are_refused_by_name_for_every_new_option() {
    let window: Value = serde_json::from_str(super::WINDOW).unwrap();
    let options = [
        ("sf_allocation", json!({"algorithm_target_ha":1.0})),
        (
            "df_allocation",
            json!({"algorithm_target_ha":1.0,"thresholds_ha":[0.0],
            "uniform_preparation":window}),
        ),
        ("thc", json!({"rank":2})),
        ("parallel_factory", json!({"factories":2})),
        (
            "factory_optimization",
            json!({"factories":[1,2],"levels":[1,2],"distances":[3,5],
            "objective":"qubits"}),
        ),
        (
            "heterogeneous_optimization",
            json!({"factories":[1,2],"levels":[1,2],
            "distances":[3,5],"data_distances":[3,5],"objective":"qubits"}),
        ),
        // The controls that only modify a family are refused the same way,
        // each alone, before any complaint about the family they lack.
        ("joint_allocation", json!(true)),
        (
            "thc_allocation",
            json!({"algorithm_target_ha":1.0,"coefficient_bits":[7,8],
            "rotation_bits":[7,8],"preparation_bits":[7,8]}),
        ),
        ("thc_rotation_precision", json!(true)),
        ("thc_preparation_bits", json!(8)),
        ("df_rotation_precision", json!(true)),
    ];
    for family in ["X2C-UHF", "X2C-ROHF", "X2C-UKS"] {
        // The plain open-shell job is a current request; only the options are not.
        canonical_spec(&serde_json::from_value(full_space(family)).unwrap()).unwrap();
        for (key, value) in &options {
            refused(
                &with(full_space(family), key, value.clone()),
                "closed-shell restricted X2C-RHF/RKS",
            );
        }
    }
    // The open-shell X2C-ROHF window, named as such.
    let rohf: Value = serde_json::from_str(include_str!(
        "../../../doc/examples/x2c-oh-rohf-active-resource.json"
    ))
    .unwrap();
    for (key, value) in &options {
        let s = with(rohf.clone(), key, value.clone());
        refused(&s, "X2C-ROHF reference or window");
        // Refused before any integral: an error, not a failed job document.
        assert!(execute(&Ctx::new(), &s).is_err());
    }
}

#[test]
fn families_need_the_enclosed_route_and_unintegrated_controls_are_named() {
    // Closed-shell, but no enclosed comparison to bind a family to.
    for base in [
        full_space("X2C-RHF"),
        serde_json::from_str(include_str!(
            "../../../doc/examples/x2c-lih-active-resource.json"
        ))
        .unwrap(),
        serde_json::from_str(include_str!(
            "../../../doc/examples/x2c-lih-nevpt2-resource.json"
        ))
        .unwrap(),
    ] {
        for (key, value) in [
            ("sf_allocation", json!({"algorithm_target_ha":1.0})),
            (
                "df_allocation",
                json!({"algorithm_target_ha":1.0,"thresholds_ha":[0.0],
                "min_rotation_bits":7,"max_rotation_bits":8}),
            ),
            ("thc", json!({"rank":2})),
        ] {
            refused(&with(base.clone(), key, value), "enclosed");
        }
        // Factory scenarios need no enclosed source: any closed-shell job.
        canonical_spec(&scenarios(base, 2)).unwrap();
    }
}

#[test]
fn unintegrated_controls_and_inadmissible_families_are_named() {
    let enclosed = serde_json::to_value(job("lih", "X2C-RHF", json!({}))).unwrap();
    for (key, value, needle) in [
        (
            "uniform_preparation",
            json!({"root_bits":8,"conditional_bits":8}),
            "top-level",
        ),
        (
            "df_rotation_precision",
            json!(true),
            "beside task.encoding.df_allocation",
        ),
        (
            "thc_rotation_precision",
            json!(true),
            "require task.encoding.thc",
        ),
        (
            "thc_preparation_bits",
            json!(8),
            "require task.encoding.thc",
        ),
        ("thc", json!({"rank":37}), "2..36"),
        ("joint_allocation", json!(true), "at least one"),
        ("logical_counts", json!(true), "logical counts"),
        (
            "thc_allocation",
            json!({"algorithm_target_ha":1.0,"coefficient_bits":[7,8],
            "rotation_bits":[7,8],"preparation_bits":[7,8]}),
            "enclosed THC fit",
        ),
    ] {
        refused(&with(enclosed.clone(), key, value), needle);
    }
    // An explicit false is the omission spelled out: the plain job's identity.
    let plain = canonical_spec(&serde_json::from_value(enclosed.clone()).unwrap()).unwrap();
    for key in [
        "df_rotation_precision",
        "joint_allocation",
        "logical_counts",
    ] {
        assert_eq!(
            canonical_spec(&with(enclosed.clone(), key, json!(false))).unwrap(),
            plain,
            "{key}"
        );
    }
    // DF allocation without orbital accounting, and an explicit false.
    let df = json!({"algorithm_target_ha":1.0,"thresholds_ha":[0.0]});
    refused(
        &with(enclosed.clone(), "df_allocation", df.clone()),
        "orbital accounting",
    );
    let mut v = enclosed.clone();
    v["task"]["encoding"]["df_rotation_precision"] = json!(false);
    refused(&with(v, "df_allocation", df), "orbital accounting");
    // Joint families on different targets, and without preparation windows.
    let mut v = serde_json::to_value(job("lih", "X2C-RHF", joint(4.0))).unwrap();
    v["task"]["encoding"]["df_allocation"]["algorithm_target_ha"] = json!(3.0);
    refused(&serde_json::from_value(v).unwrap(), "bit-identical");
    let mut v = serde_json::to_value(job("lih", "X2C-RHF", joint(4.0))).unwrap();
    v["task"]["encoding"]["sf_allocation"]
        .as_object_mut()
        .unwrap()
        .remove("uniform_preparation");
    refused(&serde_json::from_value(v).unwrap(), "uniform_preparation");
    // Eleven 6-31G functions exceed the enclosed frame: refused as such,
    // before any family is priced on it.
    let mut v = serde_json::to_value(job("lih", "X2C-RHF", joint(4.0))).unwrap();
    v["method"]["basis"] = json!("6-31G");
    let error = plan_with_ctx(&Ctx::new(), &serde_json::from_value(v).unwrap())
        .unwrap_err()
        .to_string();
    assert!(error.contains("eight full orbitals"), "{error}");
    // Accompanying properties stay refused.
    let mut v = serde_json::to_value(job("lih", "X2C-RHF", joint(4.0))).unwrap();
    v["task"]["charges"] = json!("bader");
    assert!(canonical_spec(&serde_json::from_value(v).unwrap()).is_err());
    // Every declared history is priced: an oversized family is refused whole.
    let wide = json!({"algorithm_target_ha":1.0,"uniform_preparation":{"min_root_bits":3,
        "max_root_bits":64,"min_conditional_bits":3,"max_conditional_bits":64}});
    refused(
        &with(enclosed, "sf_allocation", wide),
        "64 MiB payload envelope",
    );
}

/// Beside a rotation or a preparation window the true flag adds nothing: one
/// job, one identity. Without a window it is the only accounting and stays.
#[test]
fn a_windowed_df_allocation_has_one_identity_with_or_without_the_rotation_flag() {
    let enclosed = serde_json::to_value(job("lih", "X2C-RHF", json!({}))).unwrap();
    let df = json!({"algorithm_target_ha":1.0,"thresholds_ha":[0.0]});
    let mut flagged = enclosed.clone();
    flagged["task"]["encoding"]["df_rotation_precision"] = json!(true);
    let mut rotations = df.clone();
    rotations["min_bits"] = json!(7);
    rotations["max_bits"] = json!(8);
    let mut preparation = rotations.clone();
    rotations["min_rotation_bits"] = json!(7);
    rotations["max_rotation_bits"] = json!(8);
    preparation["uniform_preparation"] = serde_json::from_str(super::WINDOW).unwrap();
    for search in [rotations, preparation] {
        let bare =
            canonical_spec(&with(enclosed.clone(), "df_allocation", search.clone())).unwrap();
        let same = canonical_spec(&with(flagged.clone(), "df_allocation", search)).unwrap();
        assert_eq!(same, bare);
        assert_eq!(same.content_hash().unwrap(), bare.content_hash().unwrap());
        let e = same.task.encoding.as_ref().unwrap();
        assert_eq!(e.df_rotation_precision, None);
    }
    let fixed = canonical_spec(&with(flagged, "df_allocation", df)).unwrap();
    let e = fixed.task.encoding.as_ref().unwrap();
    assert_eq!(e.df_rotation_precision, Some(true));
    assert_eq!(canonical_spec(&fixed).unwrap(), fixed);
    // The checked-in windowed request with the flag added keeps its run id.
    let example: Value = serde_json::from_str(include_str!(
        "../../../doc/examples/x2c-lih-enclosed-df-allocation.json"
    ))
    .unwrap();
    let plain: JobSpec = serde_json::from_value(example.clone()).unwrap();
    let plain = plan_with_ctx(&Ctx::new(), &plain).unwrap();
    assert_eq!(plain.run_id, "5b710e56");
    let again = plan_with_ctx(
        &Ctx::new(),
        &with(example, "df_rotation_precision", json!(true)),
    )
    .unwrap();
    assert_eq!(
        serde_json::to_value(&again).unwrap(),
        serde_json::to_value(&plain).unwrap()
    );
}

/// A rank or a rank window that no admitted dimension fits is refused at
/// planning, before SCF, under the field that carries it.
#[test]
fn inadmissible_thc_ranks_and_rank_windows_are_refused_under_their_own_fields() {
    let enclosed = serde_json::to_value(job("lih", "X2C-RHF", json!({}))).unwrap();
    // Seven leaves exceed the six a three-orbital frame admits.
    let s = with(enclosed.clone(), "thc", json!({"rank":7}));
    canonical_spec(&s).unwrap();
    let error = plan_with_ctx(&Ctx::new(), &s).unwrap_err().to_string();
    assert!(error.contains("no active dimension admits"), "{error}");
    assert!(error.contains("task.encoding.thc:"), "{error}");
    // A rank three orbitals admit beside a window they do not: the refusal
    // names the window, at planning.
    let mut v = enclosed.clone();
    v["task"]["encoding"]["thc"] = json!({"rank":3});
    let widths = json!({"algorithm_target_ha":1.0,"coefficient_bits":[7,8],
        "rotation_bits":[7,8],"preparation_bits":[7,8]});
    for (window, admitted) in [([3, 4], true), ([2, 4], false), ([3, 7], false)] {
        let mut allocation = widths.clone();
        allocation["rank_window"] = json!(window);
        let s = with(v.clone(), "thc_allocation", allocation);
        canonical_spec(&s).unwrap();
        let planned = plan_with_ctx(&Ctx::new(), &s);
        assert_eq!(planned.is_ok(), admitted, "{window:?}");
        if let Err(error) = planned {
            let error = error.to_string();
            assert!(
                error.contains("task.encoding.thc_allocation.rank_window:"),
                "{error}"
            );
            assert!(error.contains("also admits the rank window"), "{error}");
        }
    }
}

#[test]
fn canonical_controls_are_idempotent_identity_bearing_and_recorded_in_the_plan() {
    let s = scenarios(
        serde_json::to_value(job("lih", "X2C-RKS", joint(4.0))).unwrap(),
        2,
    );
    let c = canonical_spec(&s).unwrap();
    assert_eq!(canonical_spec(&c).unwrap(), c);
    assert_eq!(
        canonical_spec(&JobSpec::from_toml(&c.to_toml().unwrap()).unwrap()).unwrap(),
        c
    );
    let mut alias = s.clone();
    alias.method.method = "x2c-rks".into();
    assert_eq!(canonical_spec(&alias).unwrap(), c);
    let e = c.task.encoding.as_ref().unwrap();
    // An allocation implies explicit THC orbital accounting; widths are explicit.
    assert_eq!(e.thc_rotation_precision, Some(true));
    assert_eq!((e.coefficient_bits, e.rotation_bits), (Some(8), Some(8)));
    assert_eq!(e.joint_allocation, Some(true));
    let plain = canonical_spec(&job("lih", "X2C-RKS", json!({}))).unwrap();
    assert_ne!(c.content_hash().unwrap(), plain.content_hash().unwrap());
    let plan = plan_with_ctx(&Ctx::new(), &s).unwrap();
    let before = plan_with_ctx(&Ctx::new(), &job("lih", "X2C-RKS", json!({}))).unwrap();
    assert!(plan.memory.required_bytes > before.memory.required_bytes);
    let x = plan.x2c.as_ref().unwrap().resource.as_ref().unwrap();
    assert_eq!(
        x.convention,
        "native-sf-x2c-1e-restricted-enclosed-joint-allocation/1"
    );
    assert_eq!(x.sf_allocation, e.sf_allocation);
    assert_eq!(x.df_allocation, e.df_allocation);
    assert_eq!((x.thc, x.thc_allocation), (e.thc, e.thc_allocation));
    assert_eq!(x.joint_allocation, Some(true));
    assert_eq!(x.factory_optimization, e.factory_optimization);
}

#[test]
fn checked_in_examples_are_current_requests_within_the_default_ceiling() {
    for (request, convention, residual) in [
        (
            include_str!("../../../doc/examples/x2c-lih-enclosed-sf-allocation.json"),
            "native-sf-x2c-1e-restricted-enclosed-sf-allocation/1",
            true,
        ),
        (
            include_str!("../../../doc/examples/x2c-lih-enclosed-df-allocation.json"),
            "native-sf-x2c-1e-restricted-enclosed-df-allocation/1",
            true,
        ),
        (
            include_str!("../../../doc/examples/x2c-lih-enclosed-thc.json"),
            "native-sf-x2c-1e-restricted-enclosed-thc-resource/1",
            true,
        ),
        (
            include_str!("../../../doc/examples/x2c-lih-enclosed-joint-allocation.json"),
            "native-sf-x2c-1e-restricted-enclosed-joint-allocation/1",
            true,
        ),
        (
            include_str!("../../../doc/examples/x2c-heh-factory-scenarios.json"),
            "native-sf-x2c-1e-full-space-resource/1",
            false,
        ),
    ] {
        let spec = example(request);
        // The CLI's default ceiling, four gibibytes.
        let plan = plan_with_ctx(&Ctx::new().with_memory_limit(4 << 30), &spec).unwrap();
        assert!(plan.memory.fits, "{convention}");
        let x = plan.x2c.as_ref().unwrap().resource.as_ref().unwrap();
        assert_eq!(x.convention, convention);
        let r = run(&spec);
        assert_eq!(r.run.id, plan.run_id);
        let raw = r.x2c.as_ref().unwrap().resource.as_ref().unwrap();
        assert_eq!(
            raw.active_factor_residual.is_some(),
            residual,
            "{convention}"
        );
        let report = qemicore_common::report::markdown::render(&r).unwrap();
        assert_eq!(report.contains("Active-target factor residual"), residual);
    }
}

/// MP2-natural, entropy and AVAS frames reach the same families: one prior per
/// job, complete histories and the cost minimum over what was declared.
#[test]
fn rotated_and_data_dependent_selections_carry_complete_histories() {
    use qemicore_resource::budget::active_subspace::determinants::transformed::factorized::residual;
    for (family, selection) in [
        (
            "X2C-RHF",
            json!({"selection":"natural","electrons":2,"orbitals":3}),
        ),
        ("X2C-RKS", json!({"selection":"entropy","threshold":0.1})),
        (
            "X2C-RHF",
            json!({"selection":"avas","atomic_orbitals":["H s"],"threshold":0.1}),
        ),
    ] {
        let mut v = serde_json::to_value(job("lih", family, json!({}))).unwrap();
        v["task"]["active_space"] = selection;
        v["task"]["active_space"]["diagnostic"] = json!("enclosed");
        v["task"]["active_space"]["construction"] = json!("enclosed-hermitian");
        v["task"]["encoding"] = json!({"sf_allocation":{"algorithm_target_ha":4.0,
            "min_bits":7,"max_bits":8}});
        let r = run(&serde_json::from_value(v).unwrap());
        let resource = r.resource.as_ref().unwrap();
        let bound = resource
            .active_space
            .as_ref()
            .unwrap()
            .bound
            .as_ref()
            .unwrap();
        let raw = r.x2c.as_ref().unwrap().resource.as_ref().unwrap();
        let p = raw.active_factor_residual.as_ref().unwrap();
        assert_eq!((p.orbitals, p.factors), (resource.orbitals, raw.rank));
        let combined =
            residual::compose_correction(p.operator_norm_upper_ha, bound.minus_ha, bound.plus_ha)
                .unwrap();
        assert_eq!(
            [p.combined_minus_ha, p.combined_plus_ha].map(f64::to_bits),
            combined.map(f64::to_bits)
        );
        let h = resource.encodings[0]
            .sf_enclosed_allocation
            .as_ref()
            .unwrap();
        assert_eq!(
            h.prior_correction_ha.map(f64::to_bits),
            combined.map(f64::to_bits)
        );
        assert_eq!(h.candidates.len(), raw.rank * 2);
        let best = h
            .candidates
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                let v = c.counts?;
                Some((
                    (
                        v.toffolis,
                        v.logical_qubits,
                        v.steps,
                        c.rank,
                        c.coefficient_bits,
                    ),
                    i,
                ))
            })
            .min()
            .map(|(_, i)| i);
        assert!(best.is_some(), "{family}");
        assert_eq!(h.selected, best);
    }
}

#[test]
fn cancellation_inside_any_family_stage_publishes_nothing() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    struct Watch {
        root: Ctx,
        stage: &'static str,
        leave: bool,
        fired: AtomicBool,
    }
    impl ProgressSink for Watch {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with(self.stage)
                && if self.leave {
                    matches!(p.detail, Detail::Leave { .. })
                } else {
                    matches!(p.detail, Detail::Enter)
                }
            {
                self.fired.store(true, Ordering::SeqCst);
                self.root.cancel_token().cancel();
            }
        }
    }
    let s = scenarios(
        serde_json::to_value(job("lih", "X2C-RHF", joint(4.0))).unwrap(),
        2,
    );
    for stage in [
        "x2c/resource/active-factor-residual",
        "x2c/resource/df-allocation",
        "x2c/resource/sf-allocation",
        "x2c/resource/sf-enclosure",
        "x2c/resource/df-enclosure",
        "x2c/resource/thc-allocation",
        "x2c/resource/factories",
    ] {
        for leave in [false, true] {
            let root = Ctx::new();
            let watch = Arc::new(Watch {
                root: root.clone(),
                stage,
                leave,
                fired: AtomicBool::new(false),
            });
            let ctx = root.with_progress(watch.clone());
            let mut db = SqliteStore::in_memory().unwrap();
            let r = store::execute_cached(&ctx, &s, Some(&mut db)).unwrap();
            assert!(watch.fired.load(Ordering::SeqCst), "{stage}");
            assert_eq!(r.error.unwrap().code(), "CANCELLED", "{stage}");
            assert!(r.x2c.is_none() && r.resource.is_none());
            assert_eq!(db.len().unwrap(), 0);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn capabilities_name_the_families_their_route_and_what_stays_refused() {
    let caps = qemicore_workflow::capabilities::capabilities_document().unwrap();
    let resource = &caps["x2c"]["resource"];
    let families = &resource["families"];
    assert_eq!(families["methods"], json!(["X2C-RHF", "X2C-RKS"]));
    assert_eq!(families["ao_cholesky_source"], false);
    assert_eq!(families["payload_envelope_bytes"], 64 << 20);
    for (key, convention) in [
        (
            "sf_allocation",
            "native-sf-x2c-1e-restricted-enclosed-sf-allocation/1",
        ),
        (
            "df_allocation",
            "native-sf-x2c-1e-restricted-enclosed-df-allocation/1",
        ),
        ("thc", "native-sf-x2c-1e-restricted-enclosed-thc-resource/1"),
        (
            "joint_allocation",
            "native-sf-x2c-1e-restricted-enclosed-joint-allocation/1",
        ),
    ] {
        assert_eq!(families[key]["convention"], convention);
    }
    assert_eq!(
        families["thc"]["allocation"]["convention"],
        "native-sf-x2c-1e-restricted-enclosed-thc-allocation/1"
    );
    let unsupported = resource["unsupported"].as_array().unwrap();
    for stale in [
        "THC",
        "allocation/factory optimization",
        "explicit synthesis controls",
    ] {
        assert!(unsupported.iter().all(|u| u != stale), "{stale}");
    }
    for kept in [
        "open-shell natural/entropy/AVAS selection and open-shell diagnostics",
        "allocation, THC, joint allocation and factory scenarios on an open-shell reference",
        "accompanying properties",
    ] {
        assert!(unsupported.iter().any(|u| u == kept), "{kept}");
    }
    // The plain job's base payload is what it was.
    assert_eq!(resource["cache_payload_limit_bytes"], 4 << 20);
}
