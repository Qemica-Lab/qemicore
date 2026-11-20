//! Complete owned factory records, trusted-input replay and exact comparisons.
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    hash::content_hash,
    schema::{factory_optimization as wire, parallel_factory::Resources},
};
use qemicore_resource::{
    Device, SurfaceCode,
    factory::{
        Settings,
        optimization::{self as opt, Objective, Request, Search, record},
    },
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn request() -> Request {
    Request {
        code: SurfaceCode::default(),
        device: Device::default(),
        logical_qubits: 100,
        toffolis: 1_000_000,
        model: Settings::default(),
        search: Search {
            distances: [3, 41],
            ..Search::default()
        },
    }
}

fn make(r: Request) -> (opt::Selection, record::Owned) {
    let ctx = Ctx::new();
    let s = opt::select(&ctx, r).unwrap();
    let record = record::copy(&ctx, &s).unwrap();
    (s, record)
}

fn rejected(s: &opt::Selection, r: &wire::Info) {
    assert!(!record::matches(&Ctx::new(), s, r).unwrap());
    assert!(!record::replay(&Ctx::new(), s.request(), r).unwrap());
}

fn changed(v: &mut f64) {
    *v = f64::from_bits(v.to_bits() ^ 1);
}

fn physical(o: &mut wire::Outcome) -> &mut Resources {
    match o {
        wire::Outcome::Feasible { resources } | wire::Outcome::Limited { resources, .. } => {
            resources
        }
        _ => panic!("fixture needs a physical machine"),
    }
}

#[test]
fn complete_copies_match_native_and_replay_all_outcomes_and_both_objectives() {
    for objective in [Objective::Qubits, Objective::ExpectedSeconds] {
        for case in 0..6 {
            let mut r = request();
            r.search.objective = objective;
            match case {
                1 => {
                    r.search.max_qubits = Some(0);
                    r.search.max_expected_seconds = Some(0.);
                }
                2 => r.device.error_rate = r.code.threshold,
                3 => r.toffolis = 0,
                4 => r.model.target_failure = 1e-300,
                5 => {
                    r.search.factories = [2, 4];
                    r.search.levels = [2, 3];
                    r.search.distances = [19, 23];
                }
                _ => (),
            }
            let (s, record) = make(r);
            let info = record.get();
            assert_eq!(info.candidates.len(), s.candidates().len());
            assert_eq!(info.frontier, s.frontier());
            assert_eq!(info.selected, s.selected_index());
            for (a, b) in s.candidates().iter().zip(&info.candidates) {
                assert_eq!(
                    (a.factories, a.level, a.distance),
                    (b.factories, b.level, b.distance)
                );
                match (&a.outcome, &b.outcome) {
                    (opt::Outcome::Feasible(a), wire::Outcome::Feasible { resources: b })
                    | (
                        opt::Outcome::Limited { resources: a, .. },
                        wire::Outcome::Limited { resources: b, .. },
                    ) => assert_eq!(a, b),
                    (opt::Outcome::AboveThreshold, wire::Outcome::AboveThreshold)
                    | (opt::Outcome::FailureTarget, wire::Outcome::FailureTarget) => (),
                    _ => panic!("outcome changed"),
                }
            }
            assert!(record::matches(&Ctx::new(), &s, info).unwrap());
            assert!(record::replay(&Ctx::new(), r, info).unwrap());
            if matches!(case, 1 | 2 | 4) {
                assert!(info.selected.is_none() && info.frontier.is_empty());
            }
            if case == 3 {
                assert_eq!(info.frontier, [0]);
            }
        }
    }
}

#[test]
fn every_control_and_header_field_is_compared_against_trusted_inputs() {
    let (s, r) = make(request());
    for case in 0..28 {
        let mut b = r.get().clone();
        let c = &mut b.controls;
        match case {
            0 => c.logical_qubits += 1,
            1 => c.toffolis += 1,
            2 => changed(&mut c.injection_error),
            3 => changed(&mut c.target_failure),
            4 => c.max_levels += 1,
            5 => c.max_distance -= 2,
            6 => c.toffoli_steps += 1,
            7 => changed(&mut c.error_rate),
            8 => changed(&mut c.cycle_seconds),
            9 => changed(&mut c.threshold),
            10 => changed(&mut c.prefactor),
            11 => c.factories[0] += 1,
            12 => c.factories[1] -= 1,
            13 => c.levels[0] += 1,
            14 => c.levels[1] -= 1,
            15 => c.distances[0] += 2,
            16 => c.distances[1] -= 2,
            17 => c.objective = wire::Objective::ExpectedSeconds,
            18 => c.max_qubits = Some(u64::MAX),
            19 => c.max_expected_seconds = Some(1e100),
            20 => b.method.push('x'),
            21 => b.convention.push('x'),
            22 => b.selected = None,
            23 => b.frontier.clear(),
            24 => b.candidates.pop().map(|_| ()).unwrap(),
            25 => b.selected = Some(b.candidates.len()),
            26 => b.frontier.push(usize::MAX),
            _ => b.candidates.swap(0, 1),
        }
        rejected(&s, &b);
    }
    let mut other = request();
    other.toffolis += 1;
    assert!(!record::replay(&Ctx::new(), other, r.get()).unwrap());
}

fn mutate_resource(r: &mut Resources, case: usize) {
    match case {
        0 => r.factories += 1,
        1 => r.levels += 1,
        2 => r.distance += 2,
        3 => r.t_states += 1,
        4 => r.data_tiles += 1,
        5 => r.factory_tiles += 1,
        6 => r.buffer_tiles += 1,
        7 => r.total_qubits += 1,
        8 => changed(&mut r.expected_seconds.lower),
        9 => changed(&mut r.expected_seconds.upper),
        10 => changed(&mut r.expected_factory_seconds.lower),
        11 => changed(&mut r.expected_factory_seconds.upper),
        12 => changed(&mut r.expected_code_cycles.lower),
        13 => changed(&mut r.expected_code_cycles.upper),
        14 => changed(&mut r.expected_raw_states),
        15 => changed(&mut r.output_error),
        16 => changed(&mut r.magic_state_failure_estimate),
        17 => changed(&mut r.logical_failure_upper_estimate),
        18 => changed(&mut r.total_failure_upper_estimate),
        19 => changed(&mut r.target_failure),
        _ => {
            r.level_profiles.pop().unwrap();
        }
    }
}

#[test]
fn every_unselected_resource_and_profile_field_is_compared_without_tolerance() {
    let (s, r) = make(request());
    let index = r
        .get()
        .candidates
        .iter()
        .enumerate()
        .find(|(i, c)| {
            Some(*i) != r.get().selected && matches!(c.outcome, wire::Outcome::Feasible { .. })
        })
        .unwrap()
        .0;
    for case in 0..21 {
        let mut b = r.get().clone();
        mutate_resource(physical(&mut b.candidates[index].outcome), case);
        rejected(&s, &b);
    }
    let levels = physical(&mut r.get().clone().candidates[index].outcome)
        .level_profiles
        .len();
    for level in 0..levels {
        for case in 0..8 {
            let mut b = r.get().clone();
            let p = &mut physical(&mut b.candidates[index].outcome).level_profiles[level];
            changed(match case {
                0 => &mut p.protocol.input_error,
                1 => &mut p.protocol.acceptance,
                2 => &mut p.protocol.output_error,
                3 => &mut p.protocol.expected_steps_per_output,
                4 => &mut p.protocol.expected_raw_states_per_output,
                5 => &mut p.variance_steps_per_output,
                6 => &mut p.four_state_steps.lower,
                _ => &mut p.four_state_steps.upper,
            });
            rejected(&s, &b);
        }
    }
    for case in 0..4 {
        let mut b = r.get().clone();
        let c = &mut b.candidates[index];
        match case {
            0 => c.factories += 1,
            1 => c.level += 1,
            2 => c.distance += 2,
            _ => c.outcome = wire::Outcome::FailureTarget,
        }
        rejected(&s, &b);
    }
}

#[test]
fn limited_failed_and_frontier_rows_are_not_ignored() {
    let mut req = request();
    req.search.max_qubits = Some(0);
    let (s, r) = make(req);
    let index = r
        .get()
        .candidates
        .iter()
        .position(|c| matches!(c.outcome, wire::Outcome::Limited { .. }))
        .unwrap();
    for case in 0..4 {
        let mut b = r.get().clone();
        let wire::Outcome::Limited {
            resources,
            qubits,
            expected_time,
        } = &mut b.candidates[index].outcome
        else {
            panic!()
        };
        match case {
            0 => *qubits = !*qubits,
            1 => *expected_time = !*expected_time,
            2 => resources.total_qubits += 1,
            _ => changed(&mut resources.expected_seconds.upper),
        }
        rejected(&s, &b);
    }
    let mut b = r.get().clone();
    b.candidates[0].outcome = wire::Outcome::AboveThreshold;
    rejected(&s, &b);
    req.device.error_rate = req.code.threshold;
    let (s, r) = make(req);
    let mut b = r.get().clone();
    b.candidates[0].outcome = wire::Outcome::FailureTarget;
    rejected(&s, &b);
    req = request();
    req.device.error_rate = 0.;
    req.model.injection_error = 0.;
    let (s, r) = make(req);
    assert!(r.get().frontier.len() >= 3);
    for case in 0..3 {
        let mut b = r.get().clone();
        match case {
            0 => b.frontier.swap(0, 1),
            1 => b.frontier[1] = b.frontier[0],
            _ => b.frontier[0] += 1,
        }
        rejected(&s, &b);
    }
}

#[test]
fn signed_zero_hash_aliases_and_nonfinite_corruption_fail_exact_replay() {
    let mut req = request();
    req.toffolis = 0;
    req.device.error_rate = 0.;
    req.model.injection_error = 0.;
    req.search.max_expected_seconds = Some(0.);
    let (s, r) = make(req);
    for case in 0..4 {
        let mut b = r.get().clone();
        match case {
            0 => b.controls.injection_error = -0.,
            1 => b.controls.error_rate = -0.,
            2 => b.controls.max_expected_seconds = Some(-0.),
            _ => {
                physical(&mut b.candidates[0].outcome)
                    .expected_seconds
                    .lower = -0.;
            }
        }
        assert_eq!(b, *r.get()); // Ordinary float equality and canonical hash are insufficient.
        assert_eq!(
            content_hash(&b, "test").unwrap(),
            content_hash(r.get(), "test").unwrap()
        );
        rejected(&s, &b);
    }
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut b = r.get().clone();
        physical(&mut b.candidates[0].outcome)
            .expected_seconds
            .upper = value;
        rejected(&s, &b);
    }
}

#[test]
fn exact_short_occupied_copy_replay_and_transferred_ownership_are_enforced() {
    for small in [false, true] {
        let mut req = request();
        if small {
            req.search.factories = [1, 1];
            req.search.levels = [1, 1];
            req.search.distances = [3, 3];
        }
        let native = opt::workspace_bytes(req).unwrap();
        let copy = record::workspace_bytes(req).unwrap();
        let ctx = Ctx::new().with_memory_limit(native + copy);
        let s = opt::select(&ctx, req).unwrap();
        let record = record::copy(&ctx, &s).unwrap();
        assert_eq!(ctx.memory().used(), native + copy);
        assert_eq!(record::copy(&ctx, &s).unwrap_err().code(), "MEM_EXCEEDED");
        drop(s);
        assert_eq!(ctx.memory().used(), copy);
        let (info, owner) = record.into_parts();
        assert_eq!(ctx.memory().used(), copy);
        assert!(record::replay(&ctx, req, &info).unwrap());
        assert_eq!(ctx.memory().used(), copy);
        drop(info);
        drop(owner);
        assert_eq!(ctx.memory().used(), 0);
        let (s, record) = make(req);
        let short = Ctx::new().with_memory_limit(copy - 1);
        assert_eq!(record::copy(&short, &s).unwrap_err().code(), "MEM_EXCEEDED");
        let occupied = Ctx::new().with_memory_limit(copy);
        let held = occupied.reserve_memory(1).unwrap();
        assert_eq!(
            record::copy(&occupied, &s).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        drop(held);
        assert_eq!(occupied.memory().used(), 0);
        let short = Ctx::new().with_memory_limit(native - 1);
        assert_eq!(
            record::replay(&short, req, record.get())
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
        assert!(record::matches(&Ctx::new().with_memory_limit(0), &s, record.get()).unwrap());
    }
}

struct Cancel {
    ctx: Ctx,
    stage: &'static str,
    calls: AtomicUsize,
    after: usize,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.stage) && self.calls.fetch_add(1, Ordering::SeqCst) >= self.after
        {
            self.ctx.cancel_token().cancel();
        }
    }
}
fn cancel(stage: &'static str, after: usize) -> Ctx {
    let ctx = Ctx::new();
    ctx.clone().with_progress(Arc::new(Cancel {
        ctx,
        stage,
        calls: AtomicUsize::new(0),
        after,
    }))
}

#[test]
fn copying_search_comparison_and_final_publication_cancellation_release_owners() {
    let mut req = request();
    req.device.error_rate = 0.;
    req.model.injection_error = 0.;
    let (s, r) = make(req);
    for (stage, after) in [
        ("factory-record-copy", 2),
        ("factory-record-frontier", 1),
        ("factory-record-publish", 0),
    ] {
        let ctx = cancel(stage, after);
        assert_eq!(record::copy(&ctx, &s).unwrap_err().code(), "CANCELLED");
        assert_eq!(ctx.memory().used(), 0);
    }
    for (stage, after) in [
        ("factory-record-header-candidate", 2),
        ("factory-record-header-frontier", 1),
        ("factory-optimization-candidate", 2),
        ("factory-optimization-frontier", 2),
        ("factory-record-compare-frontier", 1),
        ("factory-record-compare-candidate", 2),
        ("factory-record-compare-publish", 0),
    ] {
        let ctx = cancel(stage, after);
        assert_eq!(
            record::replay(&ctx, req, r.get()).unwrap_err().code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert_eq!(record::copy(&ctx, &s).unwrap_err().code(), "CANCELLED");
    assert_eq!(
        record::matches(&ctx, &s, r.get()).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(
        record::replay(&ctx, req, r.get()).unwrap_err().code(),
        "CANCELLED"
    );
}

#[test]
fn malformed_records_are_rejected_before_search_and_bad_trusted_inputs_propagate() {
    let (s, r) = make(request());
    for case in 0..6 {
        let mut b = r.get().clone();
        match case {
            0 => b.method.clear(),
            1 => {
                b.candidates.pop();
            }
            2 => b.frontier = vec![0; b.candidates.len() + 1],
            3 => b.selected = Some(usize::MAX),
            4 => b.frontier[0] = usize::MAX,
            _ => {
                let c = b
                    .candidates
                    .iter_mut()
                    .find(|c| matches!(c.outcome, wire::Outcome::Feasible { .. }))
                    .unwrap();
                let p = physical(&mut c.outcome);
                p.level_profiles.resize(9, p.level_profiles[0].clone());
            }
        }
        assert!(!record::replay(&Ctx::new().with_memory_limit(0), s.request(), &b).unwrap());
    }
    let mut req = request();
    req.search.factories = [0, 4];
    assert_eq!(
        record::workspace_bytes(req).unwrap_err().code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        record::replay(&Ctx::new(), req, r.get())
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    // Self-consistent recorded controls cannot suppress a native numeric failure.
    req = request();
    req.toffolis = u64::MAX;
    let mut b = r.get().clone();
    b.controls.toffolis = req.toffolis;
    let ctx = Ctx::new();
    assert_eq!(record::replay(&ctx, req, &b).unwrap_err().code(), "NUMERIC");
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn maximum_history_and_concurrent_workers_keep_complete_record_bits_identical() {
    let mut req = request();
    req.model.max_levels = 8;
    req.search.levels = [1, 8];
    req.search.distances = [3, 255];
    req.device.error_rate = 0.;
    req.model.injection_error = 0.;
    let (_, r) = make(req);
    assert_eq!(r.get().candidates.len(), 4064);
    assert!(record::replay(&Ctx::new(), req, r.get()).unwrap());
    let (expected, r) = make(request());
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..workers)
                .map(|_| scope.spawn(|| make(request())))
                .collect();
            for job in jobs {
                let (native, owned) = job.join().unwrap();
                assert!(record::matches(&Ctx::new(), &expected, owned.get()).unwrap());
                assert!(record::matches(&Ctx::new(), &native, r.get()).unwrap());
            }
        });
    }
    println!(
        "FACTORY_RECORD_WITNESS {}",
        content_hash(r.get(), "factory-record-test/1").unwrap()
    );
}

#[test]
fn integer_caps_and_physical_counts_above_f64_precision_survive_records() {
    let mut req = request();
    req.logical_qubits = 1_u64 << 59;
    req.toffolis = 2;
    req.device.error_rate = 0.;
    req.model.injection_error = 0.;
    req.search.levels = [1, 1];
    req.search.distances = [3, 3];
    req.search.objective = Objective::ExpectedSeconds;
    let (_, all) = make(req);
    let cap = match &all.get().candidates[1].outcome {
        wire::Outcome::Feasible { resources } => resources.total_qubits,
        _ => panic!(),
    };
    req.search.max_qubits = Some(cap);
    let (s, r) = make(req);
    assert_eq!(r.get().controls.max_qubits, Some(cap));
    assert_eq!(r.get().selected, Some(1));
    assert!(record::replay(&Ctx::new(), req, r.get()).unwrap());
    let mut b = r.get().clone();
    let physical = physical(&mut b.candidates[1].outcome);
    physical.total_qubits += 1;
    assert_eq!(
        (physical.total_qubits as f64).to_bits(),
        (cap as f64).to_bits()
    );
    rejected(&s, &b);
}
