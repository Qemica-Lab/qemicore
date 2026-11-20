//! End-to-end THC allocation. No scientific tolerances are relaxed.
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    schema::{
        error_term::TermKind,
        job::JobSpec,
        result::{CalcResult, EncodingInfo, Status},
        thc_allocation::{Outcome, Report},
    },
};
use qemicore_workflow::{
    execute, plan,
    store::{
        CacheKey, ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
    },
};
use serde_json::json;
use std::sync::Arc;

fn request(family: bool) -> JobSpec {
    let mut v = json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},
        "engine":{"fock":"direct","cholesky_threshold":0.01,"stability":{"mode":"off"}},
        "task":{"prop":"resource","encoding":{"thc":{"rank":2,"max_iterations":0},
            "thc_allocation":{"algorithm_target_ha":100.0,"coefficient_bits":[6,7],"rotation_bits":[6,7],"preparation_bits":[6,7]}}}});
    if family {
        v["task"]["encoding"]["thc_allocation"]["rank_window"] = json!([2, 3]);
    }
    JobSpec::from_json(&v.to_string()).unwrap()
}
fn row(r: &CalcResult) -> &EncodingInfo {
    r.resource
        .as_ref()
        .unwrap()
        .encodings
        .iter()
        .find(|e| e.encoding == "tensor-hypercontraction")
        .unwrap()
}
fn ctx(s: &JobSpec) -> Ctx {
    Ctx::new().with_memory_limit(plan(s, u64::MAX).unwrap().memory.required_bytes)
}
fn run(s: &JobSpec) -> CalcResult {
    let ctx = ctx(s);
    let r = execute(&ctx, s).unwrap();
    assert_ne!(r.status, Status::Fail, "{:?}", r.error);
    assert_eq!(ctx.memory().used(), 0);
    r
}
fn check(r: &CalcResult) {
    let e = row(r);
    check_minimum(e);
    let (info, c) = e.thc_allocation.as_ref().unwrap().selected().unwrap();
    let qpe = c.qpe_precision.unwrap();
    assert_eq!(e.rank, info.rank);
    assert_eq!(e.lambda.to_bits(), info.lambda.to_bits());
    assert_eq!(e.coefficient_bits, Some(c.bits[0]));
    assert_eq!(e.rotation_bits, Some(c.bits[1]));
    assert_eq!(e.preparation_rotation_bits, Some(c.bits[2]));
    let offset = e.energy_offset.as_ref().unwrap();
    assert_eq!(
        offset.one_body_trace.to_bits(),
        info.one_body_trace.to_bits()
    );
    assert_eq!(
        offset.factor_centering.to_bits(),
        info.factor_centering.to_bits()
    );
    let native = qemicore_resource::encoding::thc::preparation::cost(
        qemicore_resource::encoding::TensorHypercontraction {
            rank: e.rank,
            rotation_bits: c.bits[1],
        },
        &qemicore_resource::encoding::Inputs {
            spin_orbitals: 2 * r.resource.as_ref().unwrap().orbitals,
            lambda: e.lambda,
            precision: qpe,
            coefficient_bits: c.bits[0],
        },
        c.bits[2],
    )
    .unwrap();
    assert_eq!(
        (e.toffolis_per_step, e.steps, e.toffolis, e.logical_qubits),
        (
            native.toffolis_per_step,
            native.steps,
            native.toffolis,
            native.logical_qubits
        )
    );
    let Outcome::Feasible {
        toffolis,
        logical_qubits,
        ..
    } = c.outcome
    else {
        panic!("selected must be feasible")
    };
    assert_eq!(toffolis, e.toffolis);
    assert_eq!(logical_qubits, e.logical_qubits);
    assert!(c.non_qpe_bound + qpe <= info.settings.target);
    assert_eq!(
        c.non_qpe_bound.to_bits(),
        (info.settings.fixed_bound
            + ((c.coefficient_bound + c.rotation_bound) + c.preparation_bound))
            .to_bits()
    );
    let p = e.thc_preparation.as_ref().unwrap();
    assert_eq!(
        [p.coefficient_bound, p.rotation_bound, p.preparation_bound].map(f64::to_bits),
        [c.coefficient_bound, c.rotation_bound, c.preparation_bound].map(f64::to_bits)
    );
    check_budget(r);
    check_physical(e);
    let text = qemicore_common::report::markdown::render(r).unwrap();
    assert!(text.contains("THC algorithmic allocation"));
    let restored: CalcResult = serde_json::from_str(&serde_json::to_string(r).unwrap()).unwrap();
    assert_eq!(restored.resource, r.resource);
}

fn check_budget(r: &CalcResult) {
    let e = row(r);
    let (info, c) = e.thc_allocation.as_ref().unwrap().selected().unwrap();
    let qpe = c.qpe_precision.unwrap();
    let budget = e.budget.as_ref().unwrap();
    let qpes: Vec<_> = budget
        .terms
        .iter()
        .filter(|t| t.kind == TermKind::QpePrecision)
        .collect();
    assert_eq!(qpes.len(), 1);
    assert_eq!(qpes[0].magnitude().to_bits(), qpe.to_bits());
    let numeric: Vec<_> = budget
        .terms
        .iter()
        .filter(|t| t.kind == TermKind::Numeric)
        .collect();
    assert_eq!(numeric.len(), 3);
    assert_eq!(
        numeric
            .iter()
            .map(|t| t.magnitude().to_bits())
            .collect::<Vec<_>>(),
        [c.coefficient_bound, c.rotation_bound, c.preparation_bound].map(f64::to_bits)
    );
    let inherited = qemicore_tensor::reduce::sum(
        &r.resource
            .as_ref()
            .unwrap()
            .budget
            .as_ref()
            .unwrap()
            .terms
            .iter()
            .filter(|t| t.kind == TermKind::Factorization)
            .map(qemicore_common::schema::error_term::ErrorTerm::magnitude)
            .collect::<Vec<_>>(),
    );
    let fixed = e
        .thc_fit
        .as_ref()
        .map_or(inherited, |f| inherited + f.replacement_error.magnitude());
    assert_eq!(fixed.to_bits(), info.settings.fixed_bound.to_bits());
}

fn check_physical(e: &EncodingInfo) {
    use qemicore_resource::QecScheme;
    let physical = qemicore_resource::SurfaceCode::default().physical(
        qemicore_resource::Device::default(),
        e.logical_qubits,
        e.toffolis as f64,
        0.01,
    );
    assert_eq!(
        (e.code_distance, e.physical_qubits),
        (physical.distance, physical.data_qubits)
    );
    assert_eq!(e.seconds.to_bits(), physical.seconds.to_bits());
    let factory = qemicore_resource::factory::estimate(
        &Ctx::new(),
        qemicore_resource::SurfaceCode::default(),
        qemicore_resource::Device::default(),
        e.logical_qubits,
        e.toffolis,
        qemicore_resource::factory::Settings::default(),
    );
    match factory {
        Ok(factory) => assert_eq!(e.factory.as_ref(), Some(&factory)),
        Err(qemicore_common::QError::Numeric { .. }) => assert!(matches!(
            e.factory.as_ref(),
            Some(qemicore_common::schema::result::FactoryInfo::Unavailable { reason, .. })
                if reason.contains("arithmetic unavailable")
        )),
        Err(error) => panic!("unexpected factory error: {error}"),
    }
}

fn check_minimum(e: &EncodingInfo) {
    let report = e.thc_allocation.as_ref().unwrap();
    let histories: Vec<_> = match report {
        Report::Fixed { history } => vec![history],
        Report::Family { history } => history.ranks.iter().map(|r| &r.allocation).collect(),
        Report::Enclosed { .. } => panic!("legacy point fixture"),
    };
    let mut all = Vec::new();
    for h in histories {
        for c in &h.candidates {
            if let Outcome::Feasible {
                toffolis,
                logical_qubits,
                steps,
                ..
            } = c.outcome
            {
                all.push((toffolis, logical_qubits, steps, h.rank, c.bits));
            }
        }
    }
    all.sort_unstable();
    let (h, c) = report.selected().unwrap();
    assert_eq!(
        all[0],
        (e.toffolis, e.logical_qubits, e.steps, h.rank, c.bits)
    );
}

#[test]
fn ordinary_fixed_and_rank_families_match_costs_budgets_and_classical_references() {
    for family in [false, true] {
        for objective in ["factors", "integrals"] {
            for backend in ["dense", "direct", "df"] {
                let mut v = serde_json::to_value(request(family)).unwrap();
                v["engine"]["fock"] = json!(backend);
                v["task"]["encoding"]["thc"]["objective"] = json!(objective);
                let mut s = JobSpec::from_json(&v.to_string()).unwrap();
                let r = run(&s);
                check(&r);
                s.task.encoding.as_mut().unwrap().thc_allocation = None;
                let reference = run(&s);
                assert_eq!(r.energy, reference.energy);
                assert_eq!(r.unc, reference.unc);
                assert_eq!(
                    &r.resource.as_ref().unwrap().encodings[..2],
                    &reference.resource.as_ref().unwrap().encodings[..2]
                );
                assert_eq!(
                    r.resource.as_ref().unwrap().precision.to_bits(),
                    reference.resource.as_ref().unwrap().precision.to_bits()
                );
                if family {
                    let Report::Family { history } = row(&r).thc_allocation.as_ref().unwrap()
                    else {
                        panic!("family")
                    };
                    assert_eq!(history.ranks.len(), 2);
                    assert!(
                        history
                            .ranks
                            .iter()
                            .all(|r| r.allocation.candidates.len() == 8)
                    );
                } else {
                    assert_eq!(row(&r).energy_offset, row(&reference).energy_offset);
                }
            }
        }
    }
}

#[test]
fn active_frames_and_parallel_factories_use_the_selected_candidate() {
    for backend in ["dense", "direct", "df"] {
        let mut v = serde_json::to_value(request(true)).unwrap();
        v["engine"]["fock"] = json!(backend);
        v["mol"]["geom"] = json!("O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587");
        v["task"]["active_space"] = json!({"selection":"window","electrons":2,"orbitals":2});
        v["task"]["encoding"]["parallel_factory"] = json!({"factories":2});
        let s = JobSpec::from_json(&v.to_string()).unwrap();
        let r = run(&s);
        check(&r);
        assert_eq!(r.resource.as_ref().unwrap().orbitals, 2);
        let e = row(&r);
        let parallel = e.parallel_factory.as_ref().unwrap();
        let c = parallel.controls;
        let expected = qemicore_resource::factory::estimate_parallel(
            &Ctx::new(),
            qemicore_resource::SurfaceCode {
                threshold: c.threshold,
                prefactor: c.prefactor,
            },
            qemicore_resource::Device {
                error_rate: c.error_rate,
                cycle_seconds: c.cycle_seconds,
            },
            e.logical_qubits,
            e.toffolis,
            qemicore_resource::factory::Settings {
                injection_error: c.injection_error,
                target_failure: c.target_failure,
                max_levels: c.max_levels,
                max_distance: c.max_distance,
                toffoli_steps: c.toffoli_steps,
            },
            c.factories,
        )
        .unwrap();
        assert_eq!(parallel.estimate, expected);
        assert!(
            e.budget
                .as_ref()
                .unwrap()
                .terms
                .iter()
                .any(|t| t.kind == TermKind::ActiveSpace)
        );
    }
}

fn retained(method: &str, active: bool, automatic: bool) -> JobSpec {
    let mut v = serde_json::to_value(request(false)).unwrap();
    v["engine"].as_object_mut().unwrap().remove("fock");
    v["engine"]
        .as_object_mut()
        .unwrap()
        .remove("cholesky_threshold");
    v["task"]["encoding"].as_object_mut().unwrap().remove("thc");
    v["engine"]["interaction"] = json!({"kind":"thc","rank":if active {7}else{3},"cholesky_threshold":0.01,"max_iterations":0});
    v["method"]["method"] = json!(method);
    if method != "RHF" {
        v["mol"]["charge"] = json!(1);
        v["mol"]["mult"] = json!(2);
    }
    if active {
        v["mol"]["geom"] = json!("O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587");
        v["task"]["active_space"] = json!({"selection":"window","electrons":2,"orbitals":2});
    }
    if automatic {
        v["engine"]["interaction"] = json!({"kind":"automatic","family":{"cholesky_threshold":1e-12,"replacement_target_ha":100.0,"objective":"logical_toffolis","candidates":[{"kind":"thc","rank":2},{"kind":"thc","rank":3}],"thc":{"objective":"factors","max_iterations":0}}});
    }
    JobSpec::from_json(&v.to_string()).unwrap()
}

#[test]
fn retained_providers_are_not_refitted_in_full_active_or_open_shell_paths() {
    for (method, active) in [
        ("RHF", false),
        ("RHF", true),
        ("UHF", false),
        ("ROHF", false),
    ] {
        let mut s = retained(method, active, false);
        let r = run(&s);
        check(&r);
        assert!(row(&r).thc_fit.is_none());
        s.task.encoding.as_mut().unwrap().thc_allocation = None;
        let reference = run(&s);
        assert_eq!(r.energy, reference.energy);
        assert_eq!(row(&r).energy_offset, row(&reference).energy_offset);
        assert_eq!(row(&r).rank, row(&reference).rank);
        assert_eq!(
            &r.resource.as_ref().unwrap().encodings[..2],
            &reference.resource.as_ref().unwrap().encodings[..2]
        );
        let retained_hash = |r: &CalcResult| {
            serde_json::to_value(&r.factorization).unwrap()["interaction"]["retained_hash"].clone()
        };
        assert_eq!(retained_hash(&r), retained_hash(&reference));
    }
}

fn cache(s: &JobSpec) {
    let ctx = ctx(s);
    let mut store = SqliteStore::in_memory().unwrap();
    let fresh = execute_cached(&ctx, s, Some(&mut store)).unwrap();
    check(&fresh);
    let hit = execute_cached(&ctx, s, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(fresh.resource, hit.resource);
    let audit = execute_cached_verified(&ctx, s, &mut store, Verification::default()).unwrap();
    assert_eq!(
        audit.cache_audit.unwrap().outcome,
        qemicore_common::schema::cache::AuditOutcome::Matched
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn native_cache_replay_covers_fixed_family_retained_and_automatic_jobs() {
    for s in (0..4).map(|i| match i {
        0 => request(false),
        1 => request(true),
        2 => retained("RHF", false, false),
        _ => retained("RHF", false, true),
    }) {
        cache(&s);
    }
    let mut mixed = serde_json::to_value(retained("RHF", false, true)).unwrap();
    mixed["engine"]["interaction"]["family"]["candidates"]
        .as_array_mut()
        .unwrap()
        .push(json!({"kind":"spectral","spectral_threshold":0.0}));
    cache(&JobSpec::from_json(&mixed.to_string()).unwrap());
}

#[test]
fn cache_mutations_recompute_and_audited_mismatches_preserve_evidence() {
    let s = request(true);
    let ctx = ctx(&s);
    let original = execute(&ctx, &s).unwrap();
    check(&original);
    let key = CacheKey::of(&s).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    for variant in 0..12 {
        let mut v = serde_json::to_value(&original).unwrap();
        let e = v["resource"]["encodings"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|r| r["encoding"] == "tensor-hypercontraction")
            .unwrap();
        match variant {
            0 => e["thc_allocation"]["history"]["selected"] = json!([999, 0]),
            1 => {
                e["thc_allocation"]["history"]["ranks"][0]["allocation"]["candidates"][0]["coefficient_bound"] =
                    json!(9.0);
            }
            2 => e["thc_allocation"]["history"]["ranks"][1]["replacement_bound"] = json!(9.0),
            3 => e["thc_allocation"]["history"]["fit"]["objective"] = json!("integrals"),
            4 => e["toffolis"] = json!(1),
            5 => e["physical_qubits"] = json!(1),
            6 => e["coefficient_bits"] = json!(64),
            7 => e["energy_offset"]["amplification"] = json!(-0.0),
            8 => e["thc_allocation"] = serde_json::Value::Null,
            9 => e["thc_preparation"]["preparation_bound"] = json!(0.0),
            10 => {
                e["thc_allocation"]["history"]["ranks"][1]["allocation"]["candidates"][7]["qpe_precision"] =
                    json!(1.0);
            }
            _ => e["thc_allocation"]["history"]["ranks"][0]["allocation"]["lambda"] = json!(1.0),
        }
        let corrupt: CalcResult = serde_json::from_value(v).unwrap();
        store.record(&key, &corrupt, None).unwrap();
        let audited =
            execute_cached_verified(&ctx, &s, &mut store, Verification::default()).unwrap();
        assert_eq!(audited.status, Status::Fail, "mutation {variant}");
        assert_eq!(
            audited.cache_audit.unwrap().outcome,
            qemicore_common::schema::cache::AuditOutcome::Mismatch
        );
        assert_eq!(
            store.lookup(&key).unwrap().unwrap().resource,
            corrupt.resource
        );
        let repaired = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert!(!repaired.run.cached);
        assert_eq!(repaired.resource, original.resource);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exhausted_families_keep_explicit_history_warning_and_reference_costs() {
    for family in [false, true] {
        let mut s = request(family);
        s.task
            .encoding
            .as_mut()
            .unwrap()
            .thc_allocation
            .as_mut()
            .unwrap()
            .algorithm_target_ha = qemicore_common::units::Energy::hartree(1e-30);
        let r = run(&s);
        assert!(
            row(&r)
                .thc_allocation
                .as_ref()
                .unwrap()
                .selected()
                .is_none()
        );
        assert!(
            r.warnings
                .iter()
                .any(|w| w.code == "THC_ALLOCATION_TARGET_NOT_REACHED")
        );
        assert!(
            qemicore_common::report::markdown::render(&r)
                .unwrap()
                .contains("unallocated reference")
        );
        let qpe = row(&r)
            .budget
            .as_ref()
            .unwrap()
            .terms
            .iter()
            .find(|t| t.kind == TermKind::QpePrecision)
            .unwrap()
            .magnitude();
        assert_eq!(
            qpe.to_bits(),
            r.resource.as_ref().unwrap().precision.to_bits()
        );
    }
}

#[test]
fn legacy_replacement_rank_policy_and_unrepresentable_costs_remain_explicit() {
    let mut s = request(false);
    let fit = s.task.encoding.as_mut().unwrap().thc.as_mut().unwrap();
    fit.rank = 3;
    fit.replacement_target_ha = Some(qemicore_common::units::Energy::hartree(1e-8));
    let r = run(&s);
    check(&r);
    assert!(row(&r).thc_fit.as_ref().unwrap().rank_search.is_some());
    let mut s = request(false);
    s.task.encoding.as_mut().unwrap().thc.as_mut().unwrap().rank = 3;
    s.engine.cholesky_threshold = Some(1e-12);
    tighten_to_next_ulp(&mut s);
    let r = run(&s);
    let e = row(&r);
    let Report::Fixed { history } = e.thc_allocation.as_ref().unwrap() else {
        panic!("fixed history")
    };
    assert_eq!(history.selected, None);
    assert_eq!(history.candidates[0].outcome, Outcome::CostUnavailable);
    let c = &history.candidates[0];
    assert!(c.qpe_precision.is_some());
    assert!(
        qemicore_resource::encoding::thc::preparation::cost(
            qemicore_resource::encoding::TensorHypercontraction {
                rank: e.rank,
                rotation_bits: c.bits[1]
            },
            &qemicore_resource::encoding::Inputs {
                spin_orbitals: 2 * r.resource.as_ref().unwrap().orbitals,
                lambda: e.lambda,
                precision: c.qpe_precision.unwrap(),
                coefficient_bits: c.bits[0],
            },
            c.bits[2],
        )
        .is_err()
    );
}

#[test]
fn physical_overflow_does_not_discard_a_feasible_logical_allocation() {
    let mut s = request(false);
    s.task.encoding.as_mut().unwrap().parallel_factory =
        Some(serde_json::from_value(json!({"factories":2})).unwrap());
    tighten_to_next_ulp(&mut s);
    let r = run(&s);
    check(&r);
    let e = row(&r);
    assert!(matches!(
        e.factory,
        Some(qemicore_common::schema::result::FactoryInfo::Unavailable { .. })
    ));
    let p = e.parallel_factory.as_ref().unwrap();
    let c = p.controls;
    assert!(matches!(
        qemicore_resource::factory::estimate_parallel(
            &Ctx::new(),
            qemicore_resource::SurfaceCode {
                threshold: c.threshold,
                prefactor: c.prefactor
            },
            qemicore_resource::Device {
                error_rate: c.error_rate,
                cycle_seconds: c.cycle_seconds
            },
            e.logical_qubits,
            e.toffolis,
            qemicore_resource::factory::Settings {
                injection_error: c.injection_error,
                target_failure: c.target_failure,
                max_levels: c.max_levels,
                max_distance: c.max_distance,
                toffoli_steps: c.toffoli_steps,
            },
            c.factories,
        ),
        Err(qemicore_common::QError::Numeric { .. })
    ));
    assert!(matches!(&p.estimate,
        qemicore_common::schema::parallel_factory::Estimate::Unavailable { reason, .. }
            if reason.contains("arithmetic unavailable")));
    cache(&s);
}

fn tighten_to_next_ulp(s: &mut JobSpec) {
    let a = s
        .task
        .encoding
        .as_mut()
        .unwrap()
        .thc_allocation
        .as_mut()
        .unwrap();
    a.coefficient_bits = [64, 64];
    a.rotation_bits = [64, 64];
    a.preparation_bits = [64, 64];
    let probe = run(s);
    let (_, c) = row(&probe)
        .thc_allocation
        .as_ref()
        .unwrap()
        .selected()
        .unwrap();
    let target = f64::from_bits(c.non_qpe_bound.to_bits() + 1);
    s.task
        .encoding
        .as_mut()
        .unwrap()
        .thc_allocation
        .as_mut()
        .unwrap()
        .algorithm_target_ha = qemicore_common::units::Energy::hartree(target);
}

struct Probe(std::cell::Cell<Option<u64>>);
impl ResultStore for Probe {
    fn lookup(&self, _: &CacheKey) -> qemicore_common::Result<Option<CalcResult>> {
        panic!("THC allocation reads must be bounded")
    }
    fn lookup_bounded(
        &self,
        _: &CacheKey,
        bytes: u64,
    ) -> qemicore_common::Result<Option<CalcResult>> {
        self.0.set(Some(bytes));
        Ok(None)
    }
    fn record(
        &mut self,
        _: &CacheKey,
        _: &CalcResult,
        _: Option<&std::path::Path>,
    ) -> qemicore_common::Result<()> {
        Ok(())
    }
    fn backend(&self) -> &'static str {
        "allocation-probe"
    }
}

#[test]
fn cache_lookup_is_shape_bounded_and_never_precedes_full_admission() {
    for s in vec![request(true), retained("RHF", false, false)].into_boxed_slice() {
        let bytes = plan(&s, u64::MAX).unwrap().memory.required_bytes;
        let mut probe = Probe(std::cell::Cell::new(None));
        for occupied in [false, true] {
            let ctx = Ctx::new().with_memory_limit(if occupied { bytes } else { bytes - 1 });
            let held = occupied.then(|| ctx.reserve_memory(1).unwrap());
            refusal(execute_cached(&ctx, &s, Some(&mut probe)), "MEM_EXCEEDED");
            assert_eq!(probe.0.get(), None);
            drop(held);
            assert_eq!(ctx.memory().used(), 0);
        }
        let ctx = Ctx::new().with_memory_limit(bytes);
        let r = execute_cached(&ctx, &s, Some(&mut probe)).unwrap();
        check(&r);
        let limit = probe.0.get().unwrap();
        assert!(limit > 0 && limit <= 64 << 20);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn strict_controls_identity_refusals_and_default_omission_are_preserved() {
    let s = request(true);
    let canonical = qemicore_workflow::settings::canonical_spec(&s).unwrap();
    let hash = canonical.content_hash().unwrap();
    let mut explicit = s.clone();
    explicit
        .task
        .encoding
        .as_mut()
        .unwrap()
        .thc_rotation_precision = Some(true);
    assert_eq!(
        qemicore_workflow::settings::canonical_spec(&explicit)
            .unwrap()
            .content_hash()
            .unwrap(),
        hash
    );
    assert_eq!(
        qemicore_workflow::settings::canonical_spec(&canonical).unwrap(),
        canonical
    );
    let toml = s.to_toml().unwrap();
    let restored = JobSpec::from_toml(&toml).unwrap();
    assert_eq!(s, restored);
    for variant in 0..9 {
        let mut v = serde_json::to_value(&s).unwrap();
        let e = &mut v["task"]["encoding"];
        match variant {
            0 => e["thc_rotation_precision"] = json!(false),
            1 => e["thc_preparation_bits"] = json!(7),
            2 => e["thc_allocation"]["coefficient_bits"] = json!([0, 64]),
            3 => e["thc_allocation"]["rotation_bits"] = json!([7, 6]),
            4 => e["thc_allocation"]["preparation_bits"] = json!([2, 7]),
            5 => e["thc_allocation"]["algorithm_target_ha"] = json!(0.0),
            6 => e["thc"]["replacement_target_ha"] = json!(1.0),
            7 => e["thc"] = serde_json::Value::Null,
            _ => e["thc_allocation"]["rank_window"] = json!([3, 2]),
        }
        let bad = JobSpec::from_json(&v.to_string()).unwrap();
        assert!(plan(&bad, u64::MAX).is_err(), "variant {variant}");
    }
    let mut s = retained("RHF", false, false);
    s.task
        .encoding
        .as_mut()
        .unwrap()
        .thc_allocation
        .as_mut()
        .unwrap()
        .rank_window = Some([2, 3]);
    assert!(plan(&s, u64::MAX).is_err());
    let mut plain = request(false);
    plain.task.encoding.as_mut().unwrap().thc_allocation = None;
    let text = serde_json::to_string(&qemicore_workflow::settings::canonical_spec(&plain).unwrap())
        .unwrap();
    assert!(!text.contains("thc_allocation"));
    let mut huge = request(false);
    let a = huge
        .task
        .encoding
        .as_mut()
        .unwrap()
        .thc_allocation
        .as_mut()
        .unwrap();
    a.coefficient_bits = [1, 64];
    a.rotation_bits = [3, 64];
    a.preparation_bits = [3, 64];
    assert!(plan(&huge, u64::MAX).is_err());
}

struct Cancel(Ctx);
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("candidate") {
            self.0.cancel_token().cancel();
        }
    }
}
fn refusal(r: qemicore_common::Result<CalcResult>, code: &str) {
    match r {
        Err(e) => assert_eq!(e.code(), code),
        Ok(r) => {
            assert_eq!(r.status, Status::Fail);
            assert_eq!(r.error.unwrap().code(), code);
        }
    }
}
#[test]
fn whole_job_and_cache_admission_and_cancellation_are_enforced() {
    for s in vec![request(true), retained("RHF", false, false)].into_boxed_slice() {
        let bytes = plan(&s, u64::MAX).unwrap().memory.required_bytes;
        for occupied in [false, true] {
            let c = Ctx::new().with_memory_limit(if occupied { bytes } else { bytes - 1 });
            let held = occupied.then(|| c.reserve_memory(1).unwrap());
            refusal(execute(&c, &s), "MEM_EXCEEDED");
            drop(held);
            assert_eq!(c.memory().used(), 0);
        }
        let base = Ctx::new().with_memory_limit(bytes);
        let c = base.clone().with_progress(Arc::new(Cancel(base)));
        refusal(execute(&c, &s), "CANCELLED");
        assert_eq!(c.memory().used(), 0);
    }
}

#[test]
fn fine_widths_and_complete_selected_reports_are_worker_repeatable() {
    let mut s = request(true);
    let a = s
        .task
        .encoding
        .as_mut()
        .unwrap()
        .thc_allocation
        .as_mut()
        .unwrap();
    a.coefficient_bits = [64, 64];
    a.rotation_bits = [64, 64];
    a.preparation_bits = [64, 64];
    let r = run(&s);
    check(&r);
    assert!(row(&r).thc_preparation.as_ref().unwrap().combined_bound < 1e-10);
    let again = run(&s);
    assert_eq!(r.resource, again.resource);
    println!(
        "THC_WORKFLOW_ALLOCATION_WITNESS {}",
        qemicore_common::hash::content_hash(
            &format!("{:?}", r.resource),
            "thc-workflow-allocation/1"
        )
        .unwrap()
    );
    let caps = qemicore_workflow::capabilities_document().unwrap();
    assert_eq!(
        caps["resource_encoding"]["thc_allocation"]["external_runtime"],
        false
    );
    assert_eq!(
        caps["resource_encoding"]["thc_allocation"]["verification_in_progress"],
        false
    );
}
