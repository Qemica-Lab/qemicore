//! Exhaustive factory space/time optimization and unchanged legacy scenarios.
use qemicore_common::ctx::Ctx;
use qemicore_common::ctx::{Progress, ProgressSink};
use qemicore_resource::factory::optimization::{
    self as opt, Candidate, Objective, Outcome, Request, Search,
};
use qemicore_resource::{
    Device, SurfaceCode,
    factory::{self, Settings},
};
use std::sync::Arc;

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

fn run(r: Request) -> opt::Selection {
    let bytes = opt::workspace_bytes(r).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let result = opt::select(&ctx, r).unwrap();
    assert_eq!(ctx.memory().used(), bytes);
    result
}

fn available(c: &Candidate) -> Option<&factory::parallel::Resources> {
    if let Outcome::Feasible(r) = &c.outcome {
        Some(r)
    } else {
        None
    }
}

fn check_frontier(s: &opt::Selection) {
    let rows = s.candidates();
    let feasible: Vec<_> = rows
        .iter()
        .enumerate()
        .filter_map(|(i, c)| available(c).map(|r| (i, r)))
        .collect();
    let mut ordered = feasible.clone();
    ordered.sort_by(|(i, a), (j, b)| {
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
    assert_eq!(s.selected_index(), ordered.first().map(|(i, _)| *i));
    let expected: Vec<_> = feasible
        .iter()
        .filter_map(|&(i, a)| {
            let dominates = feasible.iter().any(|&(j, b)| {
                b.total_qubits <= a.total_qubits
                    && b.expected_seconds.upper <= a.expected_seconds.upper
                    && (b.total_qubits != a.total_qubits
                        || b.expected_seconds.upper.to_bits() != a.expected_seconds.upper.to_bits()
                        || j < i)
            });
            (!dominates).then_some(i)
        })
        .collect();
    assert_eq!(s.frontier(), expected);
    if let Some(i) = s.selected_index() {
        assert!(s.frontier().contains(&i));
    }
}

// Independent accepted-weight enumerator of the four-check code, not the
// runtime's syndrome dynamic program. Odd accepted weights give logical error.
fn protocol(p: f64) -> (f64, f64) {
    let mut acceptance = 0.;
    let mut odd = 0.;
    for (w, multiplicity) in [
        1., 0., 0., 35., 105., 168., 280., 435., 435., 280., 168., 105., 35., 0., 0., 1.,
    ]
    .into_iter()
    .enumerate()
    {
        let w = i32::try_from(w).unwrap();
        let term = multiplicity * p.powi(w) * (1. - p).powi(15 - w);
        acceptance += term;
        if w % 2 == 1 {
            odd += term;
        }
    }
    (acceptance, odd / acceptance)
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 2e-11 * expected.abs().max(1e-300),
        "{actual:e} != {expected:e}"
    );
}

fn independent(r: Request, c: &Candidate) -> (u64, f64, f64) {
    let (mut p, mut mean, mut variance) = (r.model.injection_error, 0.0_f64, 0.0_f64);
    for _ in 0..c.level {
        let (a, out) = protocol(p);
        let attempt = 15. * mean + 11.;
        variance = 15. * variance / a + (1. - a) * attempt.powi(2) / a.powi(2);
        mean = attempt / a;
        p = out;
    }
    let f = u64::from(c.factories);
    let tiles = r.logical_qubits + 1 + 11 * f + 15 * f * u64::from(c.level - 1) + 4;
    let lower = f64::from(4_u32.div_ceil(c.factories)) * mean;
    let upper = if c.factories == 1 {
        lower
    } else {
        (lower + (4. * variance).sqrt()).min(4. * mean)
    };
    let cycles =
        (r.toffolis as f64) * (upper + f64::from(r.model.toffoli_steps)) * f64::from(c.distance);
    let logical = tiles as f64
        * cycles
        * r.code.prefactor
        * (r.device.error_rate / r.code.threshold)
            .powi(i32::try_from(c.distance.div_ceil(2)).unwrap());
    (
        tiles * 2 * u64::from(c.distance).pow(2),
        cycles * r.device.cycle_seconds,
        4. * r.toffolis as f64 * p + logical,
    )
}

#[test]
fn complete_search_matches_independent_physics_and_union_minima() {
    for objective in [Objective::Qubits, Objective::ExpectedSeconds] {
        let mut r = request();
        r.search.objective = objective;
        let s = run(r);
        assert_eq!(s.candidates().len(), 4 * 3 * 20);
        for c in s.candidates() {
            let (q, t, failure) = independent(r, c);
            if failure <= r.model.target_failure {
                let actual = available(c).expect("independently feasible");
                assert_eq!(actual.total_qubits, q);
                close(actual.expected_seconds.upper, t);
                close(actual.total_failure_upper_estimate, failure);
                assert_eq!(actual.level_profiles.len(), c.level as usize);
            } else {
                assert!(matches!(c.outcome, Outcome::FailureTarget));
            }
        }
        check_frontier(&s);
    }
}

#[test]
fn caps_and_objectives_preserve_noiseless_tradeoffs_and_complete_limited_rows() {
    let mut r = request();
    r.device.error_rate = 0.;
    r.model.injection_error = 0.;
    r.toffolis = 2;
    r.logical_qubits = 10;
    r.search.distances = [3, 7];
    let small = run(r);
    assert_eq!(small.selected().unwrap().factories, 1);
    assert_eq!(
        small
            .frontier()
            .iter()
            .map(|&i| small.candidates()[i].factories)
            .collect::<Vec<_>>(),
        vec![1, 2, 4]
    );
    r.search.objective = Objective::ExpectedSeconds;
    let fast = run(r);
    assert_eq!(fast.selected().unwrap().factories, 4);
    let budget = small.candidates()[small.frontier()[1]]
        .outcome
        .resources()
        .unwrap();
    r.search.max_qubits = Some(budget.total_qubits);
    r.search.max_expected_seconds = Some(budget.expected_seconds.upper);
    let limited = run(r);
    assert_eq!(limited.selected().unwrap().factories, 2);
    assert!(
        limited
            .candidates()
            .iter()
            .any(|c| matches!(c.outcome, Outcome::Limited { qubits: true, .. }))
    );
    assert!(limited.candidates().iter().any(|c| matches!(
        c.outcome,
        Outcome::Limited {
            expected_time: true,
            ..
        }
    )));
    check_frontier(&limited);
    r.search.max_qubits = Some(0);
    let empty = run(r);
    assert!(empty.selected().is_none() && empty.frontier().is_empty());
    assert!(
        empty
            .candidates()
            .iter()
            .all(|c| matches!(c.outcome, Outcome::Limited { .. }))
    );
}

#[test]
fn a_later_distillation_level_can_beat_the_legacy_first_feasible_space_cost() {
    let ctx = Ctx::new();
    let mut r = request();
    r.logical_qubits = 1000;
    r.toffolis = 10_000_000;
    r.model.injection_error = 0.01;
    let first = factory::fifteen_to_one(&ctx, r.model.injection_error).unwrap();
    let second = factory::fifteen_to_one(&ctx, first.output_error).unwrap();
    let state = 4. * r.toffolis as f64 * second.output_error;
    r.model.target_failure = f64::from_bits(state.to_bits() + 1);
    r.search.factories = [1, 1];
    r.search.distances = [3, 101];
    let factory::parallel::Estimate::Estimated {
        resources: legacy, ..
    } = factory::estimate_parallel(
        &ctx,
        r.code,
        r.device,
        r.logical_qubits,
        r.toffolis,
        r.model,
        1,
    )
    .unwrap()
    else {
        panic!("legacy machine")
    };
    assert_eq!(legacy.levels, 2);
    let s = run(r);
    check_frontier(&s);
    let chosen = s.selected().unwrap();
    assert_eq!(chosen.level, 3);
    assert!(available(chosen).unwrap().total_qubits < legacy.total_qubits);
    let row = s
        .candidates()
        .iter()
        .find(|c| c.level == legacy.levels && c.distance == legacy.distance)
        .unwrap();
    assert_eq!(available(row).unwrap(), &legacy);
}

#[test]
fn zero_work_threshold_and_infeasible_targets_are_not_fabricated_machines() {
    let mut r = request();
    r.toffolis = 0;
    r.search.max_expected_seconds = Some(0.);
    let s = run(r);
    check_frontier(&s);
    assert_eq!(s.frontier(), &[0]);
    assert_eq!(available(s.selected().unwrap()).unwrap().factories, 0);
    assert!(
        s.candidates()
            .iter()
            .all(|c| available(c).unwrap().level_profiles.is_empty())
    );
    r.device.error_rate = r.code.threshold;
    let unavailable = run(r);
    assert!(unavailable.selected().is_none());
    assert!(
        unavailable
            .candidates()
            .iter()
            .all(|c| matches!(c.outcome, Outcome::AboveThreshold))
    );
    r = request();
    r.model.target_failure = 1e-100;
    r.search.levels = [1, 1];
    let exhausted = run(r);
    assert!(exhausted.selected().is_none());
    assert!(
        exhausted
            .candidates()
            .iter()
            .all(|c| matches!(c.outcome, Outcome::FailureTarget))
    );
}

struct Cancel {
    ctx: Ctx,
    stage: &'static str,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.stage) && p.iteration.is_none_or(|i| i >= 2) {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn exact_short_occupied_owned_memory_and_staged_cancellation() {
    let r = request();
    let bytes = opt::workspace_bytes(r).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let result = opt::select(&ctx, r).unwrap();
    assert_eq!(ctx.memory().used(), bytes);
    assert_eq!(opt::select(&ctx, r).unwrap_err().code(), "MEM_EXCEEDED");
    drop(result);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(opt::select(&short, r).unwrap_err().code(), "MEM_EXCEEDED");
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(opt::select(&ctx, r).unwrap_err().code(), "MEM_EXCEEDED");
    drop(held);
    for stage in [
        "factory-optimization-candidate",
        "factory-optimization-frontier",
        "factory-optimization-publish",
    ] {
        let base = Ctx::new().with_memory_limit(bytes);
        let ctx = base
            .clone()
            .with_progress(Arc::new(Cancel { ctx: base, stage }));
        assert_eq!(opt::select(&ctx, r).unwrap_err().code(), "CANCELLED");
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn invalid_controls_and_numeric_errors_never_return_a_partial_optimum() {
    for case in 0..9 {
        let mut r = request();
        match case {
            0 => r.search.factories = [0, 4],
            1 => r.search.levels = [3, 2],
            2 => r.search.distances = [4, 9],
            3 => r.search.max_expected_seconds = Some(f64::INFINITY),
            4 => r.search.levels = [1, 8],
            5 => r.search.distances = [3, 257],
            6 => r.logical_qubits = 0,
            7 => r.search.max_expected_seconds = Some(-1.),
            _ => r.search.factories = [1, 5],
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
            1 => r.logical_qubits = u64::MAX,
            _ => r.device.cycle_seconds = f64::MAX,
        }
        let ctx = Ctx::new();
        assert_eq!(opt::select(&ctx, r).unwrap_err().code(), "NUMERIC");
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn complete_histories_and_frontiers_repeat_across_workers() {
    let expected = run(request());
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let jobs = (0..workers)
                .map(|_| scope.spawn(|| run(request())))
                .collect::<Vec<_>>();
            for job in jobs {
                let s = job.join().unwrap();
                assert_eq!(s.candidates(), expected.candidates());
                assert_eq!(s.frontier(), expected.frontier());
                assert_eq!(s.selected_index(), expected.selected_index());
            }
        });
    }
    let text = format!(
        "{:?}/{:?}/{:?}",
        expected.candidates(),
        expected.frontier(),
        expected.selected_index()
    );
    println!(
        "FACTORY_OPTIMIZATION_WITNESS {}",
        qemicore_common::hash::content_hash(&text, "factory-optimization-test/1").unwrap()
    );
}

#[test]
fn maximum_and_shifted_windows_have_exact_coverage_and_admitted_ownership() {
    let mut r = request();
    r.model.max_levels = 8;
    r.search.levels = [1, 8];
    r.search.distances = [3, 255];
    r.model.injection_error = 0.;
    r.device.error_rate = 0.;
    let ctx = Ctx::new().with_memory_limit(opt::workspace_bytes(r).unwrap());
    let s = opt::select(&ctx, r).unwrap();
    assert_eq!(s.candidates().len(), 4 * 8 * 127);
    assert_eq!(ctx.memory().used(), opt::workspace_bytes(r).unwrap());
    check_frontier(&s);
    drop(s);
    assert_eq!(ctx.memory().used(), 0);
    r.search.factories = [2, 4];
    r.search.levels = [2, 3];
    r.search.distances = [5, 9];
    let s = run(r);
    assert_eq!(s.candidates().len(), 18);
    assert!(
        s.candidates().iter().all(|c| c.factories >= 2
            && (2..=3).contains(&c.level)
            && (5..=9).contains(&c.distance))
    );
    check_frontier(&s);
}

#[test]
fn physical_qubit_caps_and_order_do_not_round_large_integers_to_float() {
    let mut r = request();
    // At 18*2^59 the f64 spacing is 2048. The f=2/3 overheads are
    // 486/684 qubits, both strictly below the same half-ULP boundary.
    r.logical_qubits = 1_u64 << 59;
    r.toffolis = 2;
    r.device.error_rate = 0.;
    r.model.injection_error = 0.;
    r.search.levels = [1, 1];
    r.search.distances = [3, 3];
    let all = run(r);
    assert_eq!(all.selected().unwrap().factories, 1);
    let a = available(&all.candidates()[1]).unwrap().total_qubits;
    let b = available(&all.candidates()[2]).unwrap().total_qubits;
    assert!(a < b);
    assert_eq!((a as f64).to_bits(), (b as f64).to_bits());
    r.search.objective = Objective::ExpectedSeconds;
    r.search.max_qubits = Some(a);
    let limited = run(r);
    assert_eq!(limited.selected().unwrap().factories, 2);
    assert!(matches!(
        limited.candidates()[2].outcome,
        Outcome::Limited { qubits: true, .. }
    ));
    check_frontier(&limited);
}

#[test]
fn legacy_complete_outputs_keep_the_frozen_pre_refactor_fingerprint() {
    let mut reports = Vec::new();
    for f in 1..=4 {
        for n in [0, 2, 1_000_000_000] {
            for injection_error in [0.0, 0.001, 0.1] {
                reports.push(
                    factory::estimate_parallel(
                        &Ctx::new(),
                        SurfaceCode::default(),
                        Device::default(),
                        100,
                        n,
                        Settings {
                            injection_error,
                            ..Settings::default()
                        },
                        f,
                    )
                    .unwrap(),
                );
            }
        }
    }
    let hash =
        qemicore_common::hash::content_hash(&reports, "factory-optimization-legacy/1").unwrap();
    println!("LEGACY_FACTORY_WITNESS {hash}");
    assert_eq!(
        hash.to_string(),
        "a5b2b54f0157535e6e72d2111b55a91772c259514a7b5831248edf63d9bc49c8"
    );
}
