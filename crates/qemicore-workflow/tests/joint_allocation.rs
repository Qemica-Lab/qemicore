//! Cross-family public decisions over complete native workflow histories.
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    schema::{
        allocation::SfAllocationCounts as Counts,
        job::JobSpec,
        joint_allocation::Representation,
        result::{CalcResult, Status},
        thc_allocation::{Outcome, Report},
    },
};
use qemicore_workflow::{
    execute, plan,
    settings::canonical_spec,
    store::{
        CacheKey, ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
    },
};
use serde_json::json;
use std::sync::Arc;

fn request(family: bool) -> JobSpec {
    let preparation = json!({"min_root_bits":6,"max_root_bits":7,"min_conditional_bits":6,"max_conditional_bits":7});
    let mut value = json!({"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},
        "engine":{"fock":"direct","cholesky_threshold":0.01,"stability":{"mode":"off"}},
        "task":{"prop":"resource","encoding":{"joint_allocation":true,
            "sf_allocation":{"algorithm_target_ha":100.0,"min_bits":6,"max_bits":7,"uniform_preparation":preparation},
            "df_allocation":{"algorithm_target_ha":100.0,"thresholds_ha":[0.0,0.04,10.0],"min_bits":6,"max_bits":7,"min_rotation_bits":6,"max_rotation_bits":7,"uniform_preparation":preparation},
            "thc":{"rank":2,"max_iterations":0},
            "thc_allocation":{"algorithm_target_ha":100.0,"coefficient_bits":[6,7],"rotation_bits":[6,7],"preparation_bits":[6,7]}}}});
    if family {
        value["task"]["encoding"]["thc_allocation"]["rank_window"] = json!([2, 3]);
    }
    JobSpec::from_json(&value.to_string()).unwrap()
}
fn run(s: &JobSpec) -> CalcResult {
    let ctx = Ctx::new().with_memory_limit(plan(s, u64::MAX).unwrap().memory.required_bytes);
    let r = execute(&ctx, s).unwrap();
    assert_ne!(r.status, Status::Fail, "{:?}", r.error);
    assert_eq!(ctx.memory().used(), 0);
    r
}
fn key(c: Counts, r: Representation) -> (u64, u64, u64, u8) {
    (
        c.toffolis,
        c.logical_qubits,
        c.steps,
        match r {
            Representation::Single => 0,
            Representation::Double => 1,
            Representation::Thc => 2,
        },
    )
}
fn check(r: &CalcResult) {
    let resource = r.resource.as_ref().unwrap();
    let joint = resource.joint_allocation.as_ref().unwrap();
    let mut all = Vec::new();
    for f in &joint.families {
        match f.representation {
            Representation::Single => {
                let row = resource
                    .encodings
                    .iter()
                    .find(|e| e.encoding == "single-factorization")
                    .unwrap();
                let a = row.allocation.as_ref().unwrap();
                all.extend(
                    a.candidates
                        .iter()
                        .filter_map(|c| c.counts)
                        .map(|c| key(c, f.representation)),
                );
                assert_eq!(f.candidate, a.selected);
            }
            Representation::Double => {
                let a = resource.df_allocation.as_ref().unwrap();
                all.extend(
                    a.candidates
                        .iter()
                        .filter_map(|c| c.counts)
                        .map(|c| key(c, f.representation)),
                );
                assert_eq!(f.candidate, a.selected);
            }
            Representation::Thc => {
                let row = resource
                    .encodings
                    .iter()
                    .find(|e| e.encoding == "tensor-hypercontraction")
                    .unwrap();
                let a = row.thc_allocation.as_ref().unwrap();
                let histories: Vec<_> = match a {
                    Report::Enclosed { .. } => panic!("legacy cross-representation fixture"),
                    Report::Fixed { history } => vec![history],
                    Report::Family { history } => {
                        history.ranks.iter().map(|r| &r.allocation).collect()
                    }
                };
                for h in histories {
                    for c in &h.candidates {
                        if let Outcome::Feasible {
                            toffolis,
                            steps,
                            logical_qubits,
                            ..
                        } = c.outcome
                        {
                            all.push((toffolis, logical_qubits, steps, 2));
                        }
                    }
                }
            }
        }
        if let Some(c) = f.counts {
            let name = match f.representation {
                Representation::Single => "single-factorization",
                Representation::Double => "double-factorization",
                Representation::Thc => "tensor-hypercontraction",
            };
            let row = resource
                .encodings
                .iter()
                .find(|e| e.encoding == name)
                .unwrap();
            assert_eq!(
                (c.toffolis_per_step, c.toffolis, c.logical_qubits, c.steps),
                (
                    row.toffolis_per_step,
                    row.toffolis,
                    row.logical_qubits,
                    row.steps
                )
            );
        }
    }
    let selected = joint.selected.map(|r| {
        key(
            joint
                .families
                .iter()
                .find(|f| f.representation == r)
                .unwrap()
                .counts
                .unwrap(),
            r,
        )
    });
    assert_eq!(selected, all.into_iter().min());
    let text = qemicore_common::report::markdown::render(r).unwrap();
    assert!(text.contains("Joint allocation"));
}

#[test]
fn ordinary_fixed_family_and_objectives_choose_the_complete_union_without_changing_classical_results()
 {
    for family in [false, true] {
        for objective in ["factors", "integrals"] {
            let mut value = serde_json::to_value(request(family)).unwrap();
            value["task"]["encoding"]["thc"]["objective"] = json!(objective);
            let mut s = JobSpec::from_json(&value.to_string()).unwrap();
            let r = run(&s);
            check(&r);
            s.task.encoding.as_mut().unwrap().joint_allocation = None;
            let reference = run(&s);
            assert_eq!(r.energy, reference.energy);
            assert_eq!(r.unc, reference.unc);
            assert_eq!(
                r.resource.as_ref().unwrap().precision.to_bits(),
                reference.resource.as_ref().unwrap().precision.to_bits()
            );
        }
    }
}

fn retained(automatic: bool) -> JobSpec {
    let mut v = serde_json::to_value(request(false)).unwrap();
    let engine = v["engine"].as_object_mut().unwrap();
    engine.remove("fock");
    engine.remove("cholesky_threshold");
    v["task"]["encoding"].as_object_mut().unwrap().remove("thc");
    v["engine"]["interaction"] = if automatic {
        json!({"kind":"automatic","family":{"cholesky_threshold":1e-12,"replacement_target_ha":100.0,"objective":"logical_toffolis","candidates":[{"kind":"thc","rank":2},{"kind":"thc","rank":3}],"thc":{"max_iterations":0}}})
    } else {
        json!({"kind":"thc","rank":3,"cholesky_threshold":0.01,"max_iterations":0})
    };
    JobSpec::from_json(&v.to_string()).unwrap()
}

#[test]
fn retained_and_automatic_providers_keep_their_actual_identity_without_refitting() {
    for automatic in [false, true] {
        let mut s = retained(automatic);
        let r = run(&s);
        check(&r);
        let thc = r
            .resource
            .as_ref()
            .unwrap()
            .encodings
            .iter()
            .find(|e| e.encoding == "tensor-hypercontraction")
            .unwrap();
        assert!(thc.thc_fit.is_none());
        s.task.encoding.as_mut().unwrap().joint_allocation = None;
        let reference = run(&s);
        assert_eq!(r.energy, reference.energy);
        assert_eq!(
            serde_json::to_value(&r.factorization).unwrap()["interaction"]["retained_hash"],
            serde_json::to_value(&reference.factorization).unwrap()["interaction"]["retained_hash"]
        );
    }
}

#[test]
fn active_space_and_enabled_subsets_keep_only_declared_families_in_the_decision() {
    for mask in 1_u32..8 {
        let mut s = request(false);
        let e = s.task.encoding.as_mut().unwrap();
        if mask & 1 == 0 {
            e.sf_allocation = None;
        }
        if mask & 2 == 0 {
            e.df_allocation = None;
        }
        if mask & 4 == 0 {
            e.thc_allocation = None;
        }
        let r = run(&s);
        check(&r);
        assert_eq!(
            r.resource
                .as_ref()
                .unwrap()
                .joint_allocation
                .as_ref()
                .unwrap()
                .families
                .len(),
            mask.count_ones() as usize
        );
    }
    let mut v = serde_json::to_value(request(true)).unwrap();
    v["mol"]["geom"] = json!("O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587");
    v["task"]["active_space"] = json!({"selection":"window","electrons":2,"orbitals":2});
    check(&run(&JobSpec::from_json(&v.to_string()).unwrap()));
}

#[test]
fn canonical_controls_require_common_targets_preparation_and_real_families() {
    let s = request(true);
    let canonical = canonical_spec(&s).unwrap();
    assert_eq!(canonical_spec(&canonical).unwrap(), canonical);
    for case in 0..4 {
        let mut bad = s.clone();
        let e = bad.task.encoding.as_mut().unwrap();
        match case {
            0 => {
                e.sf_allocation.as_mut().unwrap().algorithm_target_ha =
                    qemicore_common::units::Energy::hartree(99.0);
            }
            1 => e.sf_allocation.as_mut().unwrap().uniform_preparation = None,
            2 => e.df_allocation.as_mut().unwrap().uniform_preparation = None,
            _ => {
                e.sf_allocation = None;
                e.df_allocation = None;
                e.thc_allocation = None;
            }
        }
        assert!(canonical_spec(&bad).is_err(), "case {case}");
    }
    let mut no_joint = s;
    no_joint.task.encoding.as_mut().unwrap().joint_allocation = None;
    let expected = canonical_spec(&no_joint).unwrap();
    no_joint.task.encoding.as_mut().unwrap().joint_allocation = Some(false);
    assert_eq!(canonical_spec(&no_joint).unwrap(), expected);
}

#[test]
fn exhausted_families_never_select_unallocated_reference_rows() {
    let mut s = request(true);
    let e = s.task.encoding.as_mut().unwrap();
    let t = qemicore_common::units::Energy::hartree(1e-30);
    e.sf_allocation.as_mut().unwrap().algorithm_target_ha = t;
    e.df_allocation.as_mut().unwrap().algorithm_target_ha = t;
    e.thc_allocation.as_mut().unwrap().algorithm_target_ha = t;
    let r = run(&s);
    check(&r);
    assert!(
        r.resource
            .as_ref()
            .unwrap()
            .joint_allocation
            .as_ref()
            .unwrap()
            .selected
            .is_none()
    );
    assert!(
        r.warnings
            .iter()
            .any(|w| w.code == "JOINT_ALLOCATION_TARGET_NOT_REACHED")
    );
}

#[test]
fn complete_native_cache_replay_rejects_changed_decisions_and_unselected_histories() {
    let mut sf_only = request(false);
    let e = sf_only.task.encoding.as_mut().unwrap();
    e.thc = None;
    e.thc_allocation = None;
    e.df_allocation = None;
    for s in vec![request(true), retained(false), retained(true), sf_only].into_boxed_slice() {
        let ctx = Ctx::new().with_memory_limit(plan(&s, u64::MAX).unwrap().memory.required_bytes);
        let mut store = SqliteStore::in_memory().unwrap();
        let fresh = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        check(&fresh);
        let hit = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert!(hit.run.cached);
        assert_eq!(fresh.resource, hit.resource);
        let key = CacheKey::of(&s).unwrap();
        for mutation in 0..6 {
            let mut bad = fresh.clone();
            let resource = bad.resource.as_mut().unwrap();
            match mutation {
                0 => resource.joint_allocation.as_mut().unwrap().selected = None,
                1 => resource.joint_allocation.as_mut().unwrap().target += 0.001,
                2 => resource.joint_allocation.as_mut().unwrap().families[0].candidate = None,
                3 => resource.joint_allocation.as_mut().unwrap().families[0].rank_index = Some(0),
                4 => {
                    resource.joint_allocation.as_mut().unwrap().families[0]
                        .counts
                        .as_mut()
                        .unwrap()
                        .toffolis += 1;
                }
                _ => {
                    let a = resource
                        .encodings
                        .iter_mut()
                        .find_map(|e| e.allocation.as_mut())
                        .unwrap();
                    let i = usize::from(a.selected == Some(0));
                    a.candidates[i].one_body_bound += 0.001;
                }
            }
            store.record(&key, &bad, None).unwrap();
            let audited =
                execute_cached_verified(&ctx, &s, &mut store, Verification::default()).unwrap();
            assert_eq!(
                audited.cache_audit.unwrap().outcome,
                qemicore_common::schema::cache::AuditOutcome::Mismatch
            );
            assert_eq!(store.lookup(&key).unwrap().unwrap().resource, bad.resource);
            let repaired = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
            assert!(!repaired.run.cached);
            assert_eq!(repaired.resource, fresh.resource);
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

struct Probe(std::cell::Cell<Option<u64>>);
impl ResultStore for Probe {
    fn lookup(&self, _: &CacheKey) -> qemicore_common::Result<Option<CalcResult>> {
        panic!("joint cache reads must be bounded")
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
        r: &CalcResult,
        _: Option<&std::path::Path>,
    ) -> qemicore_common::Result<()> {
        assert!((r.to_json().unwrap().len() as u64) < self.0.get().unwrap());
        Ok(())
    }
    fn backend(&self) -> &'static str {
        "joint-probe"
    }
}

#[test]
fn cache_reads_are_bounded_and_follow_whole_job_admission_even_without_thc() {
    let mut no_thc = request(false);
    let e = no_thc.task.encoding.as_mut().unwrap();
    e.thc = None;
    e.thc_allocation = None;
    for s in vec![request(true), retained(false), retained(true), no_thc].into_boxed_slice() {
        let bytes = plan(&s, u64::MAX).unwrap().memory.required_bytes;
        let mut probe = Probe(std::cell::Cell::new(None));
        let ctx = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            execute_cached(&ctx, &s, Some(&mut probe))
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(probe.0.get(), None);
        let ctx = Ctx::new().with_memory_limit(bytes);
        check(&execute_cached(&ctx, &s, Some(&mut probe)).unwrap());
        let limit = probe.0.get().unwrap();
        assert!(limit > 0 && limit <= 64 << 20);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn missing_retained_thc_and_requested_refits_are_refused_without_partial_decisions() {
    let mut s = retained(false);
    s.engine.interaction = Some(
        serde_json::from_value(
            json!({"kind":"spectral","cholesky_threshold":0.01,"spectral_threshold":0.0}),
        )
        .unwrap(),
    );
    let ctx = Ctx::new().with_memory_limit(plan(&s, u64::MAX).unwrap().memory.required_bytes);
    assert_eq!(execute(&ctx, &s).unwrap_err().code(), "INVALID_INPUT");
    assert_eq!(ctx.memory().used(), 0);
    for automatic in [false, true] {
        let mut s = retained(automatic);
        s.task
            .encoding
            .as_mut()
            .unwrap()
            .thc_allocation
            .as_mut()
            .unwrap()
            .rank_window = Some([2, 3]);
        assert!(canonical_spec(&s).is_err());
    }
}

struct Cancel(Ctx);
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("joint-allocation-workflow-publish") {
            self.0.cancel_token().cancel();
        }
    }
}
#[test]
fn whole_job_admission_and_final_publication_cancellation_are_enforced() {
    for s in vec![request(false), retained(false)].into_boxed_slice() {
        let bytes = plan(&s, u64::MAX).unwrap().memory.required_bytes;
        for occupied in [false, true] {
            let ctx = Ctx::new().with_memory_limit(if occupied { bytes } else { bytes - 1 });
            let held = occupied.then(|| ctx.reserve_memory(1).unwrap());
            assert_eq!(execute(&ctx, &s).unwrap_err().code(), "MEM_EXCEEDED");
            drop(held);
            assert_eq!(ctx.memory().used(), 0);
        }
        let base = Ctx::new().with_memory_limit(bytes);
        let ctx = base.clone().with_progress(Arc::new(Cancel(base)));
        assert_eq!(execute(&ctx, &s).unwrap_err().code(), "CANCELLED");
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn complete_joint_resource_is_worker_repeatable() {
    let s = request(true);
    let a = run(&s);
    let b = run(&s);
    check(&a);
    assert_eq!(a.resource, b.resource);
    println!(
        "JOINT_WORKFLOW_WITNESS {}",
        qemicore_common::hash::content_hash(&a.resource, "joint-workflow-test/1").unwrap()
    );
}
