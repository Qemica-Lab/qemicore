//! Full heterogeneous histories, exact replay and separately retained wire owners.
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    hash::content_hash,
    schema::{heterogeneous_factory::Resources, heterogeneous_optimization as wire},
};
use qemicore_resource::{
    Device, SurfaceCode,
    factory::{
        Settings,
        heterogeneous::optimization::{self as opt, Objective, Request, Search, Status, record},
    },
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn request() -> Request {
    Request {
        code: SurfaceCode::default(),
        device: Device {
            error_rate: 0.,
            cycle_seconds: 1e-6,
        },
        logical_qubits: 10,
        toffolis: 2,
        model: Settings {
            injection_error: 0.,
            ..Settings::default()
        },
        search: Search {
            factories: [1, 3],
            distances: [3, 5],
            data_distances: [3, 5],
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
fn physical(o: &mut wire::Outcome) -> &mut Resources {
    match o {
        wire::Outcome::Feasible { resources }
        | wire::Outcome::Limited { resources, .. }
        | wire::Outcome::FailureTarget { resources } => resources,
        wire::Outcome::AboveThreshold => panic!("fixture requires evaluated costs"),
    }
}
fn rejected(s: &opt::Selection, r: &wire::Info) {
    assert!(!record::matches(&Ctx::new(), s, r).unwrap());
    assert!(!record::replay(&Ctx::new(), s.request(), r).unwrap());
}
fn changed(v: &mut f64) {
    *v = f64::from_bits(v.to_bits() ^ 1);
}

#[test]
fn complete_histories_copy_and_replay_all_outcomes_without_losing_failed_costs() {
    for objective in [Objective::Qubits, Objective::ExpectedSeconds] {
        for case in 0..6 {
            let mut req = request();
            req.search.objective = objective;
            match case {
                1 => {
                    req.search.max_qubits = Some(0);
                    req.search.max_expected_seconds = Some(0.);
                }
                2 => req.device.error_rate = req.code.threshold,
                3 => req.toffolis = 0,
                4 => {
                    req.device.error_rate = 0.001;
                    req.model.target_failure = 1e-300;
                }
                5 => {
                    req.device.error_rate = 0.001;
                    req.model.injection_error = 0.001;
                }
                _ => (),
            }
            let (s, r) = make(req);
            assert_eq!(r.get().candidates.len(), opt::candidate_count(req).unwrap());
            assert_eq!(r.get().selected, s.selected_index());
            assert_eq!(r.get().frontier, s.frontier());
            for (a, b) in s.candidates().iter().zip(&r.get().candidates) {
                assert_eq!(a.controls().lanes, b.lanes);
                assert_eq!(a.controls().data_distance, b.data_distance);
                let costs = match (a.status(), &b.outcome) {
                    (Status::Feasible, wire::Outcome::Feasible { resources })
                    | (Status::FailureTarget, wire::Outcome::FailureTarget { resources }) => {
                        Some(resources)
                    }
                    (
                        Status::Limited {
                            qubits: q,
                            expected_time: t,
                        },
                        wire::Outcome::Limited {
                            resources,
                            qubits,
                            expected_time,
                        },
                    ) => {
                        assert_eq!((q, t), (*qubits, *expected_time));
                        Some(resources)
                    }
                    (Status::AboveThreshold, wire::Outcome::AboveThreshold) => None,
                    _ => panic!("disposition changed"),
                };
                assert_eq!(costs, a.resources());
            }
            assert!(record::matches(&Ctx::new(), &s, r.get()).unwrap());
            assert!(record::replay(&Ctx::new(), req, r.get()).unwrap());
            if matches!(case, 1 | 2 | 4) {
                assert!(r.get().selected.is_none() && r.get().frontier.is_empty());
            }
        }
    }
}

#[test]
fn every_control_header_coordinate_and_history_order_is_checked() {
    let (s, r) = make(request());
    let mutations: &[fn(&mut wire::Controls)] = &[
        |c| c.logical_qubits += 1,
        |c| c.toffolis += 1,
        |c| changed(&mut c.injection_error),
        |c| changed(&mut c.target_failure),
        |c| c.max_levels += 1,
        |c| c.max_distance -= 2,
        |c| c.toffoli_steps += 1,
        |c| changed(&mut c.error_rate),
        |c| changed(&mut c.cycle_seconds),
        |c| changed(&mut c.threshold),
        |c| changed(&mut c.prefactor),
        |c| c.factories[0] += 1,
        |c| c.factories[1] -= 1,
        |c| c.levels[0] += 1,
        |c| c.levels[1] -= 1,
        |c| c.distances[0] += 2,
        |c| c.distances[1] -= 2,
        |c| c.data_distances[0] += 2,
        |c| c.data_distances[1] -= 2,
        |c| c.max_candidates -= 1,
        |c| c.objective = wire::Objective::ExpectedSeconds,
        |c| c.max_qubits = Some(u64::MAX),
        |c| c.max_expected_seconds = Some(1e100),
    ];
    for mutate in mutations {
        let mut b = r.get().clone();
        mutate(&mut b.controls);
        rejected(&s, &b);
    }
    for case in 0..14 {
        let mut b = r.get().clone();
        match case {
            0 => b.method.push('x'),
            1 => b.convention.push('x'),
            2 => b.selected = None,
            3 => b.frontier.clear(),
            4 => {
                b.candidates.pop();
            }
            5 => b.selected = Some(b.candidates.len()),
            6 => b.frontier.push(usize::MAX),
            7 => b.candidates.swap(0, 1),
            8 => b.candidates[0].data_distance += 2,
            9 => b.candidates[0].lanes[0].distance += 2,
            10 => b.candidates[0].lanes[0].levels += 1,
            11 => b.candidates[0].lanes[0].states -= 1,
            12 => b.candidates[0].lanes.clear(),
            _ => b.candidates.push(b.candidates[0].clone()),
        }
        rejected(&s, &b);
    }
    let mut other = request();
    other.toffolis += 1;
    assert!(!record::replay(&Ctx::new(), other, r.get()).unwrap());
}

fn resource_mutations() -> Vec<fn(&mut Resources)> {
    vec![
        |r| r.data_tiles += 1,
        |r| r.ready_tiles += 1,
        |r| r.data_and_ready_qubits += 1,
        |r| r.total_qubits += 1,
        |r| r.t_states += 1,
        |r| r.meets_target = !r.meets_target,
        |r| changed(&mut r.expected_raw_states),
        |r| changed(&mut r.expected_factory_cycles.lower),
        |r| changed(&mut r.expected_factory_cycles.upper),
        |r| changed(&mut r.expected_code_cycles.lower),
        |r| changed(&mut r.expected_code_cycles.upper),
        |r| changed(&mut r.expected_seconds.lower),
        |r| changed(&mut r.expected_seconds.upper),
        |r| changed(&mut r.data_logical_failure_upper_estimate),
        |r| changed(&mut r.magic_state_failure_estimate),
        |r| changed(&mut r.logical_failure_upper_estimate),
        |r| changed(&mut r.total_failure_upper_estimate),
        |r| {
            r.lanes.pop();
        },
        |r| r.lanes[0].lane.distance += 2,
        |r| r.lanes[0].lane.levels += 1,
        |r| r.lanes[0].lane.states += 1,
        |r| r.lanes[0].tiles += 1,
        |r| r.lanes[0].qubits += 1,
        |r| r.lanes[0].t_states += 1,
        |r| changed(&mut r.lanes[0].mean_cycles_per_barrier),
        |r| changed(&mut r.lanes[0].variance_cycles_per_barrier),
        |r| changed(&mut r.lanes[0].expected_raw_states),
        |r| changed(&mut r.lanes[0].magic_state_failure_estimate),
        |r| changed(&mut r.lanes[0].logical_failure_upper_estimate),
        |r| {
            r.lanes[0].profiles.pop();
        },
        |r| changed(&mut r.lanes[0].profiles[0].protocol.input_error),
        |r| changed(&mut r.lanes[0].profiles[0].protocol.acceptance),
        |r| changed(&mut r.lanes[0].profiles[0].protocol.output_error),
        |r| changed(&mut r.lanes[0].profiles[0].protocol.expected_steps_per_output),
        |r| {
            changed(
                &mut r.lanes[0].profiles[0]
                    .protocol
                    .expected_raw_states_per_output,
            );
        },
        |r| changed(&mut r.lanes[0].profiles[0].variance_steps_per_output),
        |r| changed(&mut r.lanes[0].profiles[0].four_state_steps.lower),
        |r| changed(&mut r.lanes[0].profiles[0].four_state_steps.upper),
    ]
}

#[test]
fn every_cost_lane_and_profile_field_is_exact_in_feasible_limited_and_failed_rows() {
    for case in 0..3 {
        let mut req = request();
        req.search.factories = [2, 2];
        req.search.levels = [2, 2];
        match case {
            1 => req.search.max_qubits = Some(0),
            2 => {
                req.device.error_rate = 0.001;
                req.model.target_failure = 1e-300;
            }
            _ => (),
        }
        let (s, r) = make(req);
        for mutate in resource_mutations() {
            let mut b = r.get().clone();
            mutate(physical(&mut b.candidates[0].outcome));
            rejected(&s, &b);
        }
        // Verify later lanes/profiles too, not only the first record element.
        for case in 0..3 {
            let mut b = r.get().clone();
            let v = physical(&mut b.candidates.last_mut().unwrap().outcome);
            match case {
                0 => changed(&mut v.lanes[1].profiles[1].protocol.acceptance),
                1 => v.lanes[0].profiles.swap(0, 1),
                _ => {
                    v.lanes[1].qubits += 1;
                    v.lanes.swap(0, 1);
                }
            }
            rejected(&s, &b);
        }
    }
}

#[test]
fn tags_caps_frontier_duplicates_and_lane_permutations_are_not_accepted() {
    let mut req = request();
    req.search.max_qubits = Some(0);
    let (s, r) = make(req);
    for case in 0..5 {
        let mut b = r.get().clone();
        let costs = physical(&mut b.candidates[0].outcome).clone();
        b.candidates[0].outcome = match case {
            0 => wire::Outcome::Feasible { resources: costs },
            1 => wire::Outcome::FailureTarget { resources: costs },
            2 => wire::Outcome::AboveThreshold,
            3 => wire::Outcome::Limited {
                resources: costs,
                qubits: false,
                expected_time: false,
            },
            _ => wire::Outcome::Limited {
                resources: costs,
                qubits: true,
                expected_time: true,
            },
        };
        rejected(&s, &b);
    }
    let (s, r) = make(request());
    assert!(r.get().frontier.len() >= 2);
    for case in 0..4 {
        let mut b = r.get().clone();
        match case {
            0 => b.frontier.swap(0, 1),
            1 => b.frontier[1] = b.frontier[0],
            2 => b.selected = Some(b.candidates.len() - 1),
            _ => {
                let row = b
                    .candidates
                    .iter_mut()
                    .find(|c| c.lanes.len() > 1 && c.lanes[0] != c.lanes[1])
                    .unwrap();
                row.lanes.swap(0, 1);
                physical(&mut row.outcome).lanes.swap(0, 1);
            }
        }
        rejected(&s, &b);
    }
}

#[test]
fn signed_zero_hash_aliases_and_nonfinite_corruption_do_not_pass_replay() {
    let mut req = request();
    req.toffolis = 0;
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
        assert_eq!(b, *r.get());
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
fn exact_short_occupied_and_transferred_copy_ownership_is_enforced() {
    let req = request();
    let native = opt::workspace_bytes(req).unwrap();
    let copy = record::workspace_bytes(req).unwrap();
    let ctx = Ctx::new().with_memory_limit(native + copy);
    let s = opt::select(&ctx, req).unwrap();
    let r = record::copy(&ctx, &s).unwrap();
    assert_eq!(ctx.memory().used(), native + copy);
    assert_eq!(record::copy(&ctx, &s).unwrap_err().code(), "MEM_EXCEEDED");
    drop(s);
    assert_eq!(ctx.memory().used(), copy);
    let (info, owner) = r.into_parts();
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                assert!(record::replay(&ctx, req, &info).unwrap());
                drop(info);
                drop(owner);
            })
            .join()
            .unwrap();
    });
    assert_eq!(ctx.memory().used(), 0);
    let (s, r) = make(req);
    let short = Ctx::new().with_memory_limit(copy - 1);
    assert_eq!(record::copy(&short, &s).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(short.memory().used(), 0);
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
        record::replay(&short, req, r.get()).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    assert!(record::matches(&Ctx::new().with_memory_limit(0), &s, r.get()).unwrap());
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
fn copy_replay_and_publication_cancellation_release_all_owners() {
    let (s, r) = make(request());
    for (stage, after) in [
        ("heterogeneous-record-copy", 2),
        ("heterogeneous-record-frontier", 1),
        ("heterogeneous-record-publish", 0),
    ] {
        let ctx = cancel(stage, after);
        assert_eq!(record::copy(&ctx, &s).unwrap_err().code(), "CANCELLED");
        assert_eq!(ctx.memory().used(), 0);
    }
    for (stage, after) in [
        ("heterogeneous-record-header-candidate", 2),
        ("heterogeneous-record-header-lane", 2),
        ("heterogeneous-record-header-frontier", 1),
        ("heterogeneous-optimization-candidate", 2),
        ("heterogeneous-factory-level", 2),
        ("heterogeneous-optimization-frontier", 2),
        ("heterogeneous-record-compare-frontier", 1),
        ("heterogeneous-record-compare-candidate", 2),
        ("heterogeneous-record-compare-publish", 0),
    ] {
        let ctx = cancel(stage, after);
        assert_eq!(
            record::replay(&ctx, s.request(), r.get())
                .unwrap_err()
                .code(),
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
        record::replay(&ctx, s.request(), r.get())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}

#[test]
fn oversized_shapes_are_rejected_before_search_and_invalid_trusted_inputs_propagate() {
    let (s, r) = make(request());
    for case in 0..8 {
        let mut b = r.get().clone();
        match case {
            0 => b.method.clear(),
            1 => {
                b.candidates.pop();
            }
            2 => b.frontier = vec![0; b.candidates.len() + 1],
            3 => b.selected = Some(usize::MAX),
            4 => b.frontier[0] = usize::MAX,
            5 => {
                let lane = b.candidates[0].lanes[0];
                b.candidates[0].lanes.resize(5, lane);
            }
            6 => {
                let v = physical(&mut b.candidates[0].outcome);
                v.lanes.resize(5, v.lanes[0].clone());
            }
            _ => {
                let v = physical(&mut b.candidates[0].outcome);
                let profile = v.lanes[0].profiles[0].clone();
                v.lanes[0].profiles.resize(9, profile);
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
    req = request();
    req.toffolis = u64::MAX;
    let mut b = r.get().clone();
    b.controls.toffolis = req.toffolis;
    let ctx = Ctx::new();
    assert_eq!(record::replay(&ctx, req, &b).unwrap_err().code(), "NUMERIC");
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn maximum_history_and_concurrent_workers_preserve_complete_record_identity() {
    let mut req = request();
    req.model.max_levels = 8;
    req.search.factories = [1, 1];
    req.search.levels = [1, 8];
    req.search.distances = [3, 129];
    req.search.data_distances = [3, 17];
    let native = opt::workspace_bytes(req).unwrap();
    let copy = record::workspace_bytes(req).unwrap();
    let ctx = Ctx::new().with_memory_limit(native + copy);
    let s = opt::select(&ctx, req).unwrap();
    let r = record::copy(&ctx, &s).unwrap();
    assert_eq!(r.get().candidates.len(), 4096);
    assert_eq!(ctx.memory().used(), native + copy);
    assert!(record::matches(&Ctx::new(), &s, r.get()).unwrap());
    drop(s);
    assert!(record::replay(&ctx, req, r.get()).unwrap());
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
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
        "HETEROGENEOUS_RECORD_WITNESS {}",
        content_hash(r.get(), "heterogeneous-record-test/1").unwrap()
    );
}

#[test]
fn exact_large_counts_and_caps_survive_record_copy_and_replay() {
    let mut req = request();
    req.logical_qubits = 1_u64 << 59;
    req.search.distances = [3, 3];
    req.search.data_distances = [3, 3];
    req.search.levels = [1, 1];
    let (s, _) = make(req);
    let cap = s.candidates()[0].resources().unwrap().total_qubits;
    req.search.max_qubits = Some(cap);
    let (s, r) = make(req);
    assert_eq!(r.get().controls.max_qubits, Some(cap));
    assert!(record::replay(&Ctx::new(), req, r.get()).unwrap());
    let mut b = r.get().clone();
    let p = physical(&mut b.candidates[0].outcome);
    p.total_qubits += 1;
    assert_eq!((p.total_qubits as f64).to_bits(), (cap as f64).to_bits());
    rejected(&s, &b);
}
