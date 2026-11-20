//! Independent labelled-layout enumeration and full heterogeneous union minima.
use qemicore_common::ctx::{Ctx, Progress, ProgressSink};
use qemicore_resource::{
    Device, SurfaceCode,
    factory::{
        Settings,
        heterogeneous::{
            self as het, Lane, Outcome,
            optimization::{self as opt, Objective, Request, Search, Status},
        },
    },
};
use std::{
    collections::BTreeSet,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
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
            distances: [3, 5],
            data_distances: [3, 5],
            ..Search::default()
        },
    }
}

type Layout = Vec<(u32, u32, u32)>;
type Key = (u32, usize, Layout);

fn labelled(s: Search) -> BTreeSet<Layout> {
    let mut options = Vec::new();
    for d in (s.distances[0]..=s.distances[1]).step_by(2) {
        for l in s.levels[0]..=s.levels[1] {
            for n in 1..=4 {
                options.push((d, l, n));
            }
        }
    }
    let mut all = BTreeSet::new();
    // Enumerate every labelled Cartesian tuple, then sort and deduplicate.
    // Unlike production, neither partial-sum pruning nor canonical recursion
    // chooses which tuples to visit. Only small oracle families use this path.
    for count in s.factories[0]..=s.factories[1] {
        for mut code in 0..options.len().pow(count) {
            let mut tuple = Vec::new();
            for _ in 0..count {
                tuple.push(options[code % options.len()]);
                code /= options.len();
            }
            if tuple.iter().map(|x| x.2).sum::<u32>() == 4 {
                tuple.sort_unstable();
                all.insert(tuple);
            }
        }
    }
    all
}

fn key(c: &opt::Candidate) -> Key {
    let v = c.controls();
    (
        v.data_distance,
        v.lanes.len(),
        v.lanes
            .iter()
            .map(|l| (l.distance, l.levels, l.states))
            .collect(),
    )
}

fn check_decision(s: &opt::Selection) {
    let feasible: Vec<_> = s
        .candidates()
        .iter()
        .enumerate()
        .filter(|(_, c)| c.status() == Status::Feasible)
        .collect();
    let mut sorted = feasible.clone();
    sorted.sort_by(|(i, a), (j, b)| {
        let (a, b) = (a.resources().unwrap(), b.resources().unwrap());
        let q = a.total_qubits.cmp(&b.total_qubits);
        let t = a
            .expected_seconds
            .upper
            .total_cmp(&b.expected_seconds.upper);
        match s.request().search.objective {
            Objective::Qubits => q.then(t),
            Objective::ExpectedSeconds => t.then(q),
        }
        .then(i.cmp(j))
    });
    assert_eq!(s.selected_index(), sorted.first().map(|(i, _)| *i));
    let frontier: Vec<_> = feasible
        .iter()
        .filter_map(|&(i, a)| {
            let a = a.resources().unwrap();
            let dominated = feasible.iter().any(|&(j, b)| {
                let b = b.resources().unwrap();
                b.total_qubits <= a.total_qubits
                    && b.expected_seconds.upper <= a.expected_seconds.upper
                    && (b.total_qubits < a.total_qubits
                        || b.expected_seconds.upper < a.expected_seconds.upper
                        || j < i)
            });
            (!dominated).then_some(i)
        })
        .collect();
    assert_eq!(s.frontier(), frontier);
    if let Some(i) = s.selected_index() {
        assert!(s.frontier().contains(&i));
    }
}

#[test]
fn complete_canonical_histories_match_independent_labelled_oracle_and_native_costs() {
    for factories in [[1, 4], [2, 3], [4, 4]] {
        for objective in [Objective::Qubits, Objective::ExpectedSeconds] {
            let mut r = request();
            r.search.factories = factories;
            r.search.objective = objective;
            let layouts = labelled(r.search);
            let expected: BTreeSet<Key> = (3..=5)
                .step_by(2)
                .flat_map(|d| layouts.iter().map(move |l| (d, l.len(), l.clone())))
                .collect();
            assert_eq!(opt::candidate_count(r).unwrap(), expected.len());
            let e = opt::select(&Ctx::new(), r).unwrap();
            let keys: Vec<_> = e.candidates().iter().map(key).collect();
            assert_eq!(keys, expected.into_iter().collect::<Vec<_>>());
            for candidate in e.candidates() {
                let c = candidate.controls();
                let native = het::estimate(
                    &Ctx::new(),
                    het::Request {
                        code: r.code,
                        device: r.device,
                        logical_qubits: r.logical_qubits,
                        toffolis: r.toffolis,
                        model: r.model,
                        data_distance: c.data_distance,
                        lanes: &c.lanes,
                    },
                )
                .unwrap();
                assert_eq!(native.controls(), c);
                assert_eq!(native.outcome(), candidate.outcome());
                assert_eq!(candidate.status(), Status::Feasible);
            }
            check_decision(&e);
        }
    }
}

#[test]
fn noiseless_objectives_caps_and_equal_pair_frontier_ties_are_explicit() {
    let mut r = request();
    r.search.levels = [1, 1];
    let space = opt::select(&Ctx::new(), r).unwrap();
    let best = space.selected().unwrap();
    assert_eq!(
        best.controls().lanes,
        [Lane {
            distance: 3,
            levels: 1,
            states: 4
        }]
    );
    assert_eq!(best.resources().unwrap().total_qubits, 468);
    assert_eq!(
        best.resources()
            .unwrap()
            .expected_code_cycles
            .upper
            .to_bits(),
        270_f64.to_bits()
    );
    r.search.objective = Objective::ExpectedSeconds;
    let time = opt::select(&Ctx::new(), r).unwrap();
    let best = time.selected().unwrap();
    assert_eq!(
        best.controls().lanes,
        [Lane {
            distance: 3,
            levels: 1,
            states: 1
        }; 4]
    );
    assert_eq!(best.resources().unwrap().total_qubits, 1062);
    assert_eq!(
        best.resources()
            .unwrap()
            .expected_code_cycles
            .upper
            .to_bits(),
        72_f64.to_bits()
    );
    for max_qubits in [None, Some(0), Some(468), Some(1062)] {
        for max_time in [None, Some(0.), Some(72e-6), Some(270e-6)] {
            r.search.max_qubits = max_qubits;
            r.search.max_expected_seconds = max_time;
            let e = opt::select(&Ctx::new(), r).unwrap();
            for c in e.candidates() {
                let v = c.resources().unwrap();
                let qubits = max_qubits.is_some_and(|q| v.total_qubits > q);
                let expected_time = max_time.is_some_and(|t| v.expected_seconds.upper > t);
                assert_eq!(
                    c.status(),
                    if qubits || expected_time {
                        Status::Limited {
                            qubits,
                            expected_time,
                        }
                    } else {
                        Status::Feasible
                    }
                );
            }
            check_decision(&e);
        }
    }
}

#[test]
fn noisy_family_can_select_a_common_distance_without_claiming_forced_improvement() {
    let mut r = request();
    r.device = Device::default();
    r.model = Settings::default();
    r.toffolis = 10_000;
    r.search.distances = [15, 23];
    r.search.data_distances = [15, 23];
    r.search.factories = [1, 2];
    r.search.levels = [1, 2];
    let e = opt::select(&Ctx::new(), r).unwrap();
    check_decision(&e);
    assert!(
        e.candidates()
            .iter()
            .any(|c| c.status() == Status::FailureTarget)
    );
    let best = e
        .selected()
        .expect("a feasible native heterogeneous candidate");
    let common = e
        .candidates()
        .iter()
        .filter(|c| {
            c.status() == Status::Feasible
                && c.controls().lanes.iter().all(|l| {
                    l.distance == c.controls().data_distance
                        && l.levels == c.controls().lanes[0].levels
                })
        })
        .map(|c| c.resources().unwrap().total_qubits)
        .min()
        .unwrap();
    assert_eq!(best.resources().unwrap().total_qubits, common);
    assert_eq!(best.controls().data_distance, 19);
    assert_eq!(
        best.controls().lanes,
        [Lane {
            distance: 19,
            levels: 1,
            states: 4
        }]
    );
}

#[test]
fn failed_above_threshold_and_zero_work_families_keep_all_requested_layouts() {
    for mode in 0..3 {
        let mut r = request();
        match mode {
            0 => r.model.injection_error = 0.5,
            1 => r.device.error_rate = r.code.threshold,
            _ => r.toffolis = 0,
        }
        let e = opt::select(&Ctx::new(), r).unwrap();
        assert_eq!(e.candidates().len(), opt::candidate_count(r).unwrap());
        for c in e.candidates() {
            assert!(!c.controls().lanes.is_empty());
            match mode {
                0 => {
                    assert_eq!(c.status(), Status::FailureTarget);
                    assert!(
                        c.resources().unwrap().total_failure_upper_estimate
                            > r.model.target_failure
                    );
                }
                1 => {
                    assert_eq!(c.status(), Status::AboveThreshold);
                    assert_eq!(c.outcome(), &Outcome::AboveThreshold);
                }
                _ => {
                    let v = c.resources().unwrap();
                    assert_eq!(c.status(), Status::Feasible);
                    assert!(v.lanes.is_empty());
                    assert_eq!(v.ready_tiles, 0);
                }
            }
        }
        check_decision(&e);
        if mode < 2 {
            assert!(e.selected().is_none());
        }
    }
}

#[test]
fn complete_family_limit_is_checked_before_any_cost_or_allocation() {
    let mut r = request();
    r.search.levels = [1, 1];
    r.search.distances = [3, 3];
    r.search.data_distances = [3, 3];
    assert_eq!(opt::candidate_count(r).unwrap(), 5); // partitions of four
    r.search.distances = [3, 5];
    assert_eq!(opt::candidate_count(r).unwrap(), 20);
    r.search.max_candidates = 20;
    assert_eq!(opt::select(&Ctx::new(), r).unwrap().candidates().len(), 20);
    r.search.max_candidates = 19;
    let ctx = Ctx::new().with_memory_limit(1);
    assert_eq!(opt::select(&ctx, r).unwrap_err().code(), "INVALID_INPUT");
    assert_eq!(ctx.memory().used(), 0);
    r.search = Search {
        levels: [1, 8],
        distances: [3, 255],
        data_distances: [3, 255],
        ..Search::default()
    };
    r.model.max_levels = 8;
    assert_eq!(opt::candidate_count(r).unwrap_err().code(), "INVALID_INPUT");
}

#[test]
fn maximum_complete_family_has_exact_coverage_and_parent_owned_storage() {
    let mut r = request();
    r.model.max_levels = 8;
    r.search.factories = [1, 1];
    r.search.levels = [1, 8];
    r.search.distances = [3, 129];
    r.search.data_distances = [3, 17];
    assert_eq!(opt::candidate_count(r).unwrap(), opt::MAX_CANDIDATES);
    let bytes = opt::workspace_bytes(r).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let e = opt::select(&ctx, r).unwrap();
    assert_eq!(ctx.memory().used(), bytes);
    assert_eq!(e.candidates().len(), 4096);
    let mut index = 0;
    for data in (3..=17).step_by(2) {
        for distance in (3..=129).step_by(2) {
            for level in 1..=8 {
                let c = &e.candidates()[index];
                assert_eq!(key(c), (data, 1, vec![(distance, level, 4)]));
                assert_eq!(
                    c.resources().unwrap().lanes[0].profiles.len(),
                    level as usize
                );
                index += 1;
            }
        }
    }
    check_decision(&e);
    drop(e);
    assert_eq!(ctx.memory().used(), 0);
    r.search.data_distances[1] += 2;
    assert_eq!(opt::select(&ctx, r).unwrap_err().code(), "INVALID_INPUT");
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn physical_qubit_caps_do_not_round_large_exact_counts_to_float() {
    let mut r = request();
    r.logical_qubits = (1_u64 << 53) + 1;
    r.toffolis = 0;
    let exact = 18 * r.logical_qubits;
    r.search.max_qubits = Some(exact - 1);
    let excluded = opt::select(&Ctx::new(), r).unwrap();
    assert!(excluded.selected().is_none());
    assert!(excluded.candidates().iter().all(|c| c.status()
        == Status::Limited {
            qubits: true,
            expected_time: false
        }));
    r.search.max_qubits = Some(exact);
    let included = opt::select(&Ctx::new(), r).unwrap();
    assert_eq!(
        included
            .selected()
            .unwrap()
            .resources()
            .unwrap()
            .total_qubits,
        exact
    );
    assert_eq!(included.frontier(), &[0]);
    check_decision(&included);
}

struct Cancel {
    ctx: Ctx,
    stage: &'static str,
    left: AtomicUsize,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.stage) && self.left.fetch_sub(1, Ordering::Relaxed) == 1 {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn complete_nested_ownership_and_staged_cancellation_release_all_histories() {
    let r = request();
    let bytes = opt::workspace_bytes(r).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let e = opt::select(&ctx, r).unwrap();
    assert_eq!(ctx.memory().used(), bytes);
    assert_eq!(opt::select(&ctx, r).unwrap_err().code(), "MEM_EXCEEDED");
    std::thread::spawn(move || {
        assert!(!e.candidates().is_empty());
    })
    .join()
    .unwrap();
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(opt::select(&short, r).unwrap_err().code(), "MEM_EXCEEDED");
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(opt::select(&ctx, r).unwrap_err().code(), "MEM_EXCEEDED");
    drop(held);
    for (stage, count) in [
        ("heterogeneous-optimization-candidate", 3),
        ("heterogeneous-factory-level", 4),
        ("heterogeneous-optimization-frontier", 3),
        ("heterogeneous-optimization-publish", 1),
    ] {
        let base = Ctx::new().with_memory_limit(bytes);
        let ctx = base.clone().with_progress(Arc::new(Cancel {
            ctx: base,
            stage,
            left: count.into(),
        }));
        assert_eq!(opt::select(&ctx, r).unwrap_err().code(), "CANCELLED");
        assert_eq!(ctx.memory().used(), 0);
    }
    ctx.cancel_token().cancel();
    assert_eq!(opt::select(&ctx, r).unwrap_err().code(), "CANCELLED");
}

#[test]
fn malformed_controls_and_numeric_errors_never_return_a_partial_minimum() {
    for case in 0..10 {
        let mut r = request();
        match case {
            0 => r.search.factories = [0, 4],
            1 => r.search.factories = [3, 2],
            2 => r.search.levels = [1, 4],
            3 => r.search.distances = [4, 5],
            4 => r.search.data_distances = [3, 257],
            5 => r.search.max_candidates = 0,
            6 => r.search.max_candidates = opt::MAX_CANDIDATES + 1,
            7 => r.search.max_expected_seconds = Some(f64::NAN),
            8 => r.search.max_expected_seconds = Some(-1.),
            _ => r.logical_qubits = 0,
        }
        assert_eq!(
            opt::select(&Ctx::new(), r).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    for case in 0..3 {
        let mut r = request();
        match case {
            0 => r.toffolis = u64::MAX,
            1 => r.logical_qubits = u64::MAX / 20,
            _ => r.device.cycle_seconds = f64::MAX,
        }
        let ctx = Ctx::new();
        assert_eq!(opt::select(&ctx, r).unwrap_err().code(), "NUMERIC");
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn concurrent_workers_preserve_all_controls_outcomes_and_decisions() {
    let r = request();
    let base = opt::select(&Ctx::new(), r).unwrap();
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            for _ in 0..workers {
                let base = &base;
                scope.spawn(move || {
                    let e = opt::select(&Ctx::new(), r).unwrap();
                    assert_eq!(e.request(), base.request());
                    assert_eq!(e.selected_index(), base.selected_index());
                    assert_eq!(e.frontier(), base.frontier());
                    assert_eq!(e.candidates().len(), base.candidates().len());
                    for (a, b) in e.candidates().iter().zip(base.candidates()) {
                        assert_eq!(a.controls(), b.controls());
                        assert_eq!(a.outcome(), b.outcome());
                        assert_eq!(a.status(), b.status());
                    }
                });
            }
        });
    }
}
