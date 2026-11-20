//! Enclosed joint decisions preserve complete independent family histories.
use super::*;
use qemicore_common::schema::{
    allocation::SfAllocationCounts as Counts,
    joint_allocation::Representation,
    thc_allocation::{Outcome, Report},
};

fn request(mut s: JobSpec, mask: u8, family: bool, target: f64) -> JobSpec {
    let p = json!({"min_root_bits":7,"max_root_bits":8,"min_conditional_bits":7,"max_conditional_bits":8});
    let mut e = json!({"joint_allocation":true,"coefficient_bits":8,"rotation_bits":8});
    if mask & 1 != 0 {
        e["sf_allocation"] =
            json!({"algorithm_target_ha":target,"min_bits":7,"max_bits":8,"uniform_preparation":p});
    }
    if mask & 2 != 0 {
        e["df_allocation"] = json!({"algorithm_target_ha":target,"thresholds_ha":[0.,0.1,1000.],"min_bits":7,"max_bits":8,"min_rotation_bits":7,"max_rotation_bits":8,"uniform_preparation":p});
    }
    if mask & 4 != 0 {
        e["thc"] = json!({"rank":2,"max_iterations":0});
        e["thc_allocation"] = json!({"algorithm_target_ha":target,"coefficient_bits":[7,8],"rotation_bits":[7,8],"preparation_bits":[7,8]});
        if family {
            e["thc_allocation"]["rank_window"] = json!([2, 3]);
        }
    }
    s.task.encoding = Some(serde_json::from_value(e).unwrap());
    s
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
fn thc_counts(o: Outcome) -> Option<Counts> {
    if let Outcome::Feasible {
        toffolis_per_step,
        steps,
        toffolis,
        logical_qubits,
        preparation_rotation_bits,
    } = o
    {
        Some(Counts {
            toffolis_per_step,
            steps,
            toffolis,
            logical_qubits,
            preparation_rotation_bits,
        })
    } else {
        None
    }
}
fn check(r: &CalcResult, mask: u8) {
    let resource = r.resource.as_ref().unwrap();
    let j = resource.joint_allocation.as_ref().unwrap();
    assert_eq!(j.method, "native-enclosed-cross-representation-workflow/1");
    assert_eq!(j.families.len(), mask.count_ones() as usize);
    let mut all = Vec::new();
    for f in &j.families {
        let (candidate, rank, counts) = match f.representation {
            Representation::Single => {
                let h = resource.encodings[0]
                    .sf_enclosed_allocation
                    .as_ref()
                    .unwrap();
                all.extend(
                    h.candidates
                        .iter()
                        .filter_map(|c| c.counts)
                        .map(|c| key(c, f.representation)),
                );
                (
                    h.selected,
                    None,
                    h.selected.and_then(|i| h.candidates[i].counts),
                )
            }
            Representation::Double => {
                let h = resource.df_enclosed_allocation.as_ref().unwrap();
                all.extend(
                    h.candidates
                        .iter()
                        .filter_map(|c| c.counts)
                        .map(|c| key(c, f.representation)),
                );
                (
                    h.selected,
                    None,
                    h.selected.and_then(|i| h.candidates[i].counts),
                )
            }
            Representation::Thc => {
                let row = resource
                    .encodings
                    .iter()
                    .find(|e| e.encoding == "tensor-hypercontraction")
                    .unwrap();
                let Report::Enclosed { history: h } = row.thc_allocation.as_ref().unwrap() else {
                    panic!("enclosed required")
                };
                check_thc_allowance(row, h);
                all.extend(
                    h.ranks
                        .iter()
                        .flat_map(|r| &r.candidates)
                        .filter_map(|c| thc_counts(c.outcome))
                        .map(|c| key(c, f.representation)),
                );
                (
                    h.selected.map(|(_, c)| c),
                    h.settings.rank_window.and(h.selected.map(|(r, _)| r)),
                    h.selected
                        .and_then(|(r, c)| thc_counts(h.ranks[r].candidates[c].outcome)),
                )
            }
        };
        assert_eq!(
            (f.candidate, f.rank_index, f.counts),
            (candidate, rank, counts)
        );
    }
    assert_eq!(
        j.selected.map(|r| key(
            j.families
                .iter()
                .find(|f| f.representation == r)
                .unwrap()
                .counts
                .unwrap(),
            r
        )),
        all.into_iter().min()
    );
    assert!(
        qemicore_common::report::markdown::render(r)
            .unwrap()
            .contains(&j.convention)
    );
    assert_eq!(
        serde_json::from_str::<CalcResult>(&r.to_json().unwrap())
            .unwrap()
            .resource,
        r.resource
    );
}

fn check_thc_allowance(
    row: &qemicore_common::schema::result::EncodingInfo,
    h: &qemicore_common::schema::thc_allocation::enclosed::Info,
) {
    if let Some((rank, index)) = h.selected {
        let c = &h.ranks[rank].candidates[index];
        let actual = row
            .thc_preparation
            .as_ref()
            .unwrap()
            .enclosure
            .as_ref()
            .unwrap();
        let used = factorized::residual::compose_correction(
            actual.operator_norm_upper_ha,
            h.prior_bound_ha,
            h.prior_bound_ha,
        )
        .unwrap()[0];
        assert_eq!(c.non_qpe_bound.to_bits(), used.to_bits());
    }
}

#[test]
fn enclosed_joint_all_family_subsets_preserve_independent_histories_and_winners() {
    // A single-family reference depends on its bit and, for THC, the rank window.
    let alone = |bit, family| {
        let mut s = request(small(), bit, family, 1000.);
        s.task.encoding.as_mut().unwrap().joint_allocation = None;
        run(&Ctx::new(), &s)
    };
    let (single, double) = (alone(1, false), alone(2, false));
    let (tensor, windowed) = (alone(4, false), alone(4, true));
    for mask in 1..=7 {
        for family in [false, true] {
            // The rank window is a THC control: without THC both passes are one job.
            if family && mask & 4 == 0 {
                continue;
            }
            let s = request(small(), mask, family, 1000.);
            let r = run(&Ctx::new(), &s);
            check(&r, mask);
            let joint = r.resource.as_ref().unwrap();
            for (bit, name, a) in [
                (1, "single-factorization", &single),
                (2, "double-factorization", &double),
                (
                    4,
                    "tensor-hypercontraction",
                    if family { &windowed } else { &tensor },
                ),
            ] {
                if mask & bit == 0 {
                    continue;
                }
                let a = a.resource.as_ref().unwrap();
                assert_eq!(
                    joint.encodings.iter().find(|e| e.encoding == name),
                    a.encodings.iter().find(|e| e.encoding == name)
                );
                if bit == 2 {
                    assert_eq!(joint.df_enclosed_allocation, a.df_enclosed_allocation);
                }
            }
            assert_eq!(
                canonical_spec(&canonical_spec(&s).unwrap()).unwrap(),
                canonical_spec(&s).unwrap()
            );
        }
    }
}

#[test]
fn enclosed_joint_selectors_backends_exhaustion_and_strict_controls() {
    for selector in ["window", "natural", "avas", "entropy"] {
        let baseline = run(&Ctx::new(), &job(selector));
        let n = baseline.resource.as_ref().unwrap().orbitals;
        for backend in [Some("dense"), Some("direct"), Some("df"), None] {
            let mut s = request(job(selector), 7, true, 10000.);
            let e = s.task.encoding.as_mut().unwrap();
            e.thc.as_mut().unwrap().rank = n;
            e.thc_allocation.as_mut().unwrap().rank_window = Some([n, n + 1]);
            s.engine.fock = backend.map(str::to_string);
            check(&run(&Ctx::new(), &s), 7);
        }
    }
    let s = request(small(), 7, true, 1e-30);
    let r = run(&Ctx::new(), &s);
    check(&r, 7);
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
    let mut mixed = request(small(), 7, true, 1000.);
    mixed
        .task
        .encoding
        .as_mut()
        .unwrap()
        .df_allocation
        .as_mut()
        .unwrap()
        .thresholds_ha = vec![qemicore_common::units::Energy::hartree(1000.)];
    let mixed = run(&Ctx::new(), &mixed);
    check(&mixed, 7);
    let decision = mixed
        .resource
        .as_ref()
        .unwrap()
        .joint_allocation
        .as_ref()
        .unwrap();
    assert!(decision.selected.is_some());
    assert_ne!(decision.selected, Some(Representation::Double));
    assert!(
        decision
            .families
            .iter()
            .find(|f| f.representation == Representation::Double)
            .unwrap()
            .counts
            .is_none()
    );
    for field in [
        "target",
        "preparation",
        "no_family",
        "dense",
        "construction",
    ] {
        let mut s = request(small(), 7, true, 1000.);
        let e = s.task.encoding.as_mut().unwrap();
        match field {
            "target" => {
                e.sf_allocation.as_mut().unwrap().algorithm_target_ha =
                    qemicore_common::units::Energy::hartree(1000_f64.next_up());
            }
            "preparation" => e.df_allocation.as_mut().unwrap().uniform_preparation = None,
            "no_family" => {
                e.sf_allocation = None;
                e.df_allocation = None;
                e.thc_allocation = None;
            }
            "dense" => s.engine.cholesky_threshold = None,
            _ => {
                s.task.active_space.as_mut().unwrap().construction = None;
            }
        }
        assert!(canonical_spec(&s).is_err(), "{field}");
    }
}

#[test]
fn enclosed_joint_large_summed_histories_and_payload_ceiling() {
    let mut s = request(small(), 7, true, 1000.);
    let a = s
        .task
        .encoding
        .as_mut()
        .unwrap()
        .df_allocation
        .as_mut()
        .unwrap();
    a.thresholds_ha = vec![qemicore_common::units::Energy::hartree(0.)];
    a.min_bits = Some(1);
    a.max_bits = Some(64);
    let bytes = plan(&s, u64::MAX).unwrap().memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    let r = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    check(&r, 7);
    assert!(r.to_json().unwrap().len() > 1 << 20);
    let warm = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    assert!(warm.run.cached);
    assert_eq!(warm.resource, r.resource);
    let w = s
        .task
        .encoding
        .as_mut()
        .unwrap()
        .df_allocation
        .as_mut()
        .unwrap()
        .uniform_preparation
        .as_mut()
        .unwrap();
    w.max_root_bits = 64;
    w.max_conditional_bits = 64;
    assert!(plan(&s, u64::MAX).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn enclosed_joint_cache_replays_decision_and_each_family() {
    let s = request(small(), 7, true, 1000.);
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().unwrap();
    let key = CacheKey::of(&s).unwrap();
    let original = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    check(&original, 7);
    assert!(
        execute_cached(&ctx, &s, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    for mutation in 0..9 {
        let mut stale = original.clone();
        let r = stale.resource.as_mut().unwrap();
        match mutation {
            0 => r.joint_allocation = None,
            1 => {
                r.joint_allocation.as_mut().unwrap().method =
                    "native-cross-representation-workflow/1".into();
            }
            2 => r.joint_allocation.as_mut().unwrap().selected = None,
            3 => r.joint_allocation.as_mut().unwrap().families[0].candidate = None,
            4 => {
                r.joint_allocation.as_mut().unwrap().families[0]
                    .counts
                    .as_mut()
                    .unwrap()
                    .toffolis += 1;
            }
            5 => {
                r.encodings[0]
                    .sf_enclosed_allocation
                    .as_mut()
                    .unwrap()
                    .prior_bound_ha = 0.;
            }
            6 => r.df_enclosed_allocation.as_mut().unwrap().candidates[0].restored_total_ha += 1.,
            7 => {
                let Report::Enclosed { history } = r
                    .encodings
                    .last_mut()
                    .unwrap()
                    .thc_allocation
                    .as_mut()
                    .unwrap()
                else {
                    panic!()
                };
                history.ranks[0].candidates[0].non_qpe_bound = 0.;
            }
            _ => r.joint_allocation.as_mut().unwrap().convention.clear(),
        }
        store.record(&key, &stale, None).unwrap();
        let fresh = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert!(!fresh.run.cached, "mutation {mutation}");
        assert_eq!(fresh.resource, original.resource);
    }
}

#[test]
fn enclosed_joint_memory_cancellation_and_workers() {
    let s = request(small(), 7, true, 1000.);
    let bytes = plan(&s, u64::MAX).unwrap().memory.required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let mut store = SqliteStore::in_memory().unwrap();
    let r = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    check(&r, 7);
    assert!(
        execute_cached(&ctx, &s, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        execute_cached(&short, &s, Some(&mut NoLookup))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        execute_cached(&ctx, &s, Some(&mut NoLookup))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    for stage in [
        "joint-enclosed-validate",
        "joint-enclosed-bind",
        "joint-enclosed-families",
        "joint-allocation-workflow-publish",
    ] {
        let ctx = Ctx::new();
        let live = ctx
            .clone()
            .with_progress(std::sync::Arc::new(Cancel(ctx.clone(), stage)));
        assert_eq!(
            execute_cached(&live, &s, Some(&mut NoLookup))
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        assert_eq!(pool.install(|| run(&ctx, &s)).resource, r.resource);
    }
}
