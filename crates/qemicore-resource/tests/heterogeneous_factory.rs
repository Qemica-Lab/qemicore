//! Independent heterogeneous retry distributions, storage and fault accounting.
use qemicore_common::ctx::{Ctx, Progress, ProgressSink};
use qemicore_resource::{
    Device, SurfaceCode,
    factory::{
        self, Settings,
        heterogeneous::{self as het, Lane, Outcome, Request, Resources},
    },
};
use std::sync::Arc;

const LANES: [Lane; 3] = [
    Lane {
        distance: 3,
        levels: 1,
        states: 2,
    },
    Lane {
        distance: 5,
        levels: 2,
        states: 1,
    },
    Lane {
        distance: 7,
        levels: 1,
        states: 1,
    },
];

fn request(lanes: &[Lane]) -> Request<'_> {
    Request {
        code: SurfaceCode::default(),
        device: Device::default(),
        logical_qubits: 10,
        toffolis: 2,
        model: Settings::default(),
        data_distance: 9,
        lanes,
    }
}

fn resources(e: &het::Evaluation) -> &Resources {
    let Outcome::Evaluated(r) = e.outcome() else {
        panic!("{e:?}")
    };
    r
}

fn close(a: f64, b: f64) {
    assert!(
        (a - b).abs() <= 3e-11 * b.abs().max(1e-280),
        "{a:e} != {b:e}"
    );
}

#[test]
fn mixed_noiseless_lanes_have_hand_counted_cycles_qubits_and_raw_inputs() {
    let mut r = request(&LANES);
    r.device.error_rate = 0.;
    r.model.injection_error = 0.;
    let ctx = Ctx::new();
    let e = het::estimate(&ctx, r).unwrap();
    let got = resources(&e);
    assert_eq!((got.data_tiles, got.ready_tiles, got.t_states), (11, 4, 8));
    assert_eq!(got.data_and_ready_qubits, 2430);
    assert_eq!(got.total_qubits, 5006);
    assert_eq!(got.expected_raw_states.to_bits(), 540_f64.to_bits());
    assert_eq!(
        got.expected_factory_cycles.lower.to_bits(),
        1760_f64.to_bits()
    );
    assert_eq!(got.expected_code_cycles.lower.to_bits(), 1778_f64.to_bits());
    assert_eq!(
        got.expected_code_cycles.lower.to_bits(),
        got.expected_code_cycles.upper.to_bits()
    );
    assert_eq!(got.total_failure_upper_estimate.to_bits(), 0_f64.to_bits());
    assert!(got.meets_target);
    for (lane, (tiles, qubits, mean)) in
        got.lanes
            .iter()
            .zip([(11, 198, 66_f64), (26, 1300, 880.), (11, 1078, 77.)])
    {
        assert_eq!((lane.tiles, lane.qubits), (tiles, qubits));
        assert_eq!(lane.mean_cycles_per_barrier.to_bits(), mean.to_bits());
        assert_eq!(lane.variance_cycles_per_barrier.to_bits(), 0_f64.to_bits());
    }
    assert_eq!(ctx.memory().used(), het::workspace_bytes(r).unwrap());
    drop(e);
    assert_eq!(ctx.memory().used(), 0);
}

// Accepted codeword weight enumerator, independent of the native syndrome DP.
fn protocol(p: f64) -> (f64, f64) {
    let (mut a, mut odd) = (0., 0.);
    for (w, multiplicity) in [
        1., 0., 0., 35., 105., 168., 280., 435., 435., 280., 168., 105., 35., 0., 0., 1.,
    ]
    .into_iter()
    .enumerate()
    {
        let w = i32::try_from(w).unwrap();
        let term = multiplicity * p.powi(w) * (1. - p).powi(15 - w);
        a += term;
        if w % 2 == 1 {
            odd += term;
        }
    }
    (a, odd / a)
}

#[test]
fn every_lane_profile_and_idle_tile_fault_uses_its_own_distance() {
    for injection in [0.001, 0.1, 0.5] {
        let lanes = [
            Lane {
                distance: 255,
                levels: 8,
                states: 3,
            },
            Lane {
                distance: 11,
                levels: 3,
                states: 1,
            },
        ];
        let mut r = request(&lanes);
        r.model.max_levels = 8;
        r.model.injection_error = injection;
        let e = het::estimate(&Ctx::new(), r).unwrap();
        let got = resources(&e);
        let duration = got.expected_code_cycles.upper;
        let rate = |d: u32| {
            r.code.prefactor
                * (r.device.error_rate / r.code.threshold)
                    .powi(i32::try_from(d.div_ceil(2)).unwrap())
        };
        let mut failure = 15. * duration * rate(9);
        close(got.data_logical_failure_upper_estimate, failure);
        let (mut state_failure, mut raw, mut sum_mean, mut sum_variance) = (0., 0., 0., 0.);
        let mut max_mean = 0_f64;
        let mut qubits = 2430;
        for lane in &got.lanes {
            let (mut p, mut mean, mut var, mut inputs) = (injection, 0_f64, 0_f64, 1.);
            for profile in &lane.profiles {
                let (a, out) = protocol(p);
                let attempt = 15. * mean + 11.;
                var = 15. * var / a + (1. - a) * attempt.powi(2) / a.powi(2);
                mean = attempt / a;
                inputs *= 15. / a;
                close(profile.protocol.input_error, p);
                close(profile.protocol.acceptance, a);
                close(profile.protocol.output_error, out);
                close(profile.protocol.expected_steps_per_output, mean);
                close(profile.variance_steps_per_output, var);
                close(profile.protocol.expected_raw_states_per_output, inputs);
                p = out;
            }
            assert_eq!(lane.profiles.len(), lane.lane.levels as usize);
            let tiles = 11 + 15 * u64::from(lane.lane.levels - 1);
            let distance = f64::from(lane.lane.distance);
            let states = f64::from(lane.lane.states);
            close(lane.mean_cycles_per_barrier, states * mean * distance);
            close(
                lane.variance_cycles_per_barrier,
                states * var * distance.powi(2),
            );
            close(
                lane.logical_failure_upper_estimate,
                tiles as f64 * duration * rate(lane.lane.distance),
            );
            sum_mean += lane.mean_cycles_per_barrier;
            sum_variance += lane.variance_cycles_per_barrier;
            max_mean = max_mean.max(lane.mean_cycles_per_barrier);
            failure += tiles as f64 * duration * rate(lane.lane.distance);
            state_failure += 2. * states * p;
            raw += 2. * states * inputs;
            qubits += tiles * 2 * u64::from(lane.lane.distance).pow(2);
        }
        close(got.expected_factory_cycles.lower, 2. * max_mean);
        close(
            got.expected_factory_cycles.upper,
            2. * sum_mean.min(max_mean + sum_variance.sqrt()),
        );
        close(got.logical_failure_upper_estimate, failure);
        close(got.magic_state_failure_estimate, state_failure);
        close(got.total_failure_upper_estimate, failure + state_failure);
        close(got.expected_raw_states, raw);
        assert_eq!(got.total_qubits, qubits);
        assert_eq!(
            got.meets_target,
            failure + state_failure <= r.model.target_failure
        );
    }
}

#[test]
fn equal_distances_recover_existing_parallel_counts_and_model_moments() {
    for factories in 1..=4 {
        for toffolis in [0, 2, 1_000_000] {
            let ctx = Ctx::new();
            let base = request(&LANES);
            let old = factory::estimate_parallel(
                &ctx,
                base.code,
                base.device,
                10,
                toffolis,
                base.model,
                factories,
            )
            .unwrap();
            let factory::parallel::Estimate::Estimated {
                resources: legacy, ..
            } = old
            else {
                panic!()
            };
            let lanes: Vec<_> = (0..factories)
                .map(|i| Lane {
                    distance: legacy.distance,
                    levels: legacy.levels.max(1),
                    states: 4 / factories + u32::from(i < 4 % factories),
                })
                .collect();
            let r = Request {
                toffolis,
                data_distance: legacy.distance,
                ..request(&lanes)
            };
            let e = het::estimate(&ctx, r).unwrap();
            let got = resources(&e);
            assert_eq!(got.total_qubits, legacy.total_qubits);
            assert_eq!(got.t_states, legacy.t_states);
            for (a, b) in [
                (
                    got.expected_code_cycles.lower,
                    legacy.expected_code_cycles.lower,
                ),
                (
                    got.expected_code_cycles.upper,
                    legacy.expected_code_cycles.upper,
                ),
                (got.expected_seconds.upper, legacy.expected_seconds.upper),
                (got.expected_raw_states, legacy.expected_raw_states),
                (
                    got.total_failure_upper_estimate,
                    legacy.total_failure_upper_estimate,
                ),
            ] {
                close(a, b);
            }
            assert!(got.meets_target);
        }
    }
}

#[test]
fn unequal_distance_barrier_bounds_contain_independent_retry_distribution() {
    let lanes = [
        Lane {
            distance: 3,
            levels: 1,
            states: 2,
        },
        Lane {
            distance: 5,
            levels: 1,
            states: 1,
        },
        Lane {
            distance: 9,
            levels: 1,
            states: 1,
        },
    ];
    for p in [0., 0.001, 0.01, 0.1] {
        let (acceptance, _) = protocol(p);
        assert!(acceptance >= 0.2);
        let cdfs: Vec<Vec<f64>> = lanes
            .iter()
            .map(|lane| {
                let m = lane.states;
                let (mut probability, mut total) = (0., 0.);
                (0_u32..=1000)
                    .map(|n| {
                        if n == m {
                            probability = acceptance.powi(i32::try_from(m).unwrap());
                        } else if n > m {
                            probability *= f64::from(n - 1) / f64::from(n - m) * (1. - acceptance);
                        }
                        total += probability;
                        total.min(1.)
                    })
                    .collect()
            })
            .collect();
        // Integer-cycle survival sum; 1000 attempts has negligible tail at a>=0.2.
        let exact: f64 = (0..99_000_usize)
            .map(|time| {
                1. - lanes
                    .iter()
                    .zip(&cdfs)
                    .map(|(lane, cdf)| cdf[(time / (11 * lane.distance as usize)).min(1000)])
                    .product::<f64>()
            })
            .sum();
        let mut r = request(&lanes);
        r.toffolis = 1;
        r.model.injection_error = p;
        let e = het::estimate(&Ctx::new(), r).unwrap();
        let bounds = resources(&e).expected_factory_cycles;
        assert!(
            exact >= bounds.lower - 2e-8 && exact <= bounds.upper + 2e-8,
            "{p}: {exact}, {bounds:?}"
        );
    }
}

#[test]
fn lane_permutations_and_concurrent_workers_preserve_complete_outputs() {
    let ctx = Ctx::new();
    let base = het::estimate(&ctx, request(&LANES)).unwrap();
    for workers in [1, 2, 8] {
        std::thread::scope(|s| {
            for worker in 0..workers {
                let expected = &base;
                let ctx = &ctx;
                s.spawn(move || {
                    let mut lanes = LANES;
                    lanes.rotate_left(worker % 3);
                    if worker % 2 == 0 {
                        lanes.reverse();
                    }
                    let e = het::estimate(ctx, request(&lanes)).unwrap();
                    assert_eq!(e.controls(), expected.controls());
                    assert_eq!(e.outcome(), expected.outcome());
                });
            }
        });
    }
    drop(base);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn zero_work_above_threshold_and_missed_targets_are_distinct() {
    let mut r = request(&LANES);
    r.toffolis = 0;
    let e = het::estimate(&Ctx::new(), r).unwrap();
    let got = resources(&e);
    assert_eq!(got.total_qubits, 10 * 2 * 9 * 9);
    assert_eq!((got.data_tiles, got.ready_tiles, got.t_states), (10, 0, 0));
    assert!(got.lanes.is_empty());
    assert_eq!(e.controls().lanes, LANES);
    assert_eq!(got.expected_seconds.upper.to_bits(), 0_f64.to_bits());
    assert_eq!(got.total_failure_upper_estimate.to_bits(), 0_f64.to_bits());
    assert!(got.meets_target);
    r.device.error_rate = r.code.threshold;
    assert_eq!(
        het::estimate(&Ctx::new(), r).unwrap().outcome(),
        &Outcome::AboveThreshold
    );
    r = request(&LANES);
    r.model.injection_error = 0.5;
    let e = het::estimate(&Ctx::new(), r).unwrap();
    let got = resources(&e);
    assert!(!got.meets_target);
    assert_eq!(got.lanes.len(), 3);
    assert!(got.magic_state_failure_estimate > r.model.target_failure);
    assert!(got.expected_seconds.upper > 0.);
}

#[test]
fn explicit_assignment_changes_waiting_and_large_integer_counts_stay_exact() {
    let lanes = [
        Lane {
            distance: 3,
            levels: 1,
            states: 3,
        },
        Lane {
            distance: 9,
            levels: 1,
            states: 1,
        },
    ];
    let mut r = request(&lanes);
    r.model.injection_error = 0.;
    r.device.error_rate = 0.;
    let balanced_owner = het::estimate(&Ctx::new(), r).unwrap();
    let balanced = resources(&balanced_owner);
    assert_eq!(
        balanced.expected_factory_cycles.upper.to_bits(),
        198_f64.to_bits()
    );
    let mut alternative = lanes;
    alternative[0].states = 1;
    alternative[1].states = 3;
    let mut swapped = Request {
        lanes: &alternative,
        ..r
    };
    let e = het::estimate(&Ctx::new(), swapped).unwrap();
    let unbalanced = resources(&e);
    assert_eq!(
        unbalanced.expected_factory_cycles.upper.to_bits(),
        594_f64.to_bits()
    );
    assert_eq!(balanced.total_qubits, unbalanced.total_qubits);
    swapped.toffolis = (1_u64 << 53) + 1;
    let e = het::estimate(&Ctx::new(), swapped).unwrap();
    let large = resources(&e);
    assert_eq!(e.controls().toffolis, swapped.toffolis);
    assert_eq!(large.t_states, 4 * swapped.toffolis);
    assert_eq!(
        large.lanes.iter().map(|l| l.t_states).sum::<u64>(),
        large.t_states
    );
    for lane in &large.lanes {
        assert_eq!(
            lane.t_states,
            swapped.toffolis * u64::from(lane.lane.states)
        );
    }
}

struct Cancel {
    ctx: Ctx,
    stage: &'static str,
    remaining: std::sync::atomic::AtomicUsize,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.stage)
            && self
                .remaining
                .fetch_sub(1, std::sync::atomic::Ordering::Relaxed)
                == 1
        {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn retained_admission_and_entry_middle_final_cancellation_release_everything() {
    let r = request(&LANES);
    let bytes = het::workspace_bytes(r).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let e = het::estimate(&ctx, r).unwrap();
    assert_eq!(ctx.memory().used(), bytes);
    assert_eq!(het::estimate(&ctx, r).unwrap_err().code(), "MEM_EXCEEDED");
    std::thread::spawn(move || {
        assert_eq!(resources(&e).lanes.len(), 3);
    })
    .join()
    .unwrap();
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(het::estimate(&short, r).unwrap_err().code(), "MEM_EXCEEDED");
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(het::estimate(&ctx, r).unwrap_err().code(), "MEM_EXCEEDED");
    drop(held);
    for (stage, remaining) in [
        ("heterogeneous-factory-level", 3),
        ("heterogeneous-factory-publish", 1),
    ] {
        let base = Ctx::new().with_memory_limit(bytes);
        let ctx = base.clone().with_progress(Arc::new(Cancel {
            ctx: base,
            stage,
            remaining: remaining.into(),
        }));
        assert_eq!(het::estimate(&ctx, r).unwrap_err().code(), "CANCELLED");
        assert_eq!(ctx.memory().used(), 0);
    }
    ctx.cancel_token().cancel();
    assert_eq!(het::estimate(&ctx, r).unwrap_err().code(), "CANCELLED");
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn malformed_layouts_and_arithmetic_overflow_never_produce_partial_costs() {
    for zero in [false, true] {
        for case in 0..10 {
            let mut lanes = LANES;
            let mut r = request(&LANES);
            if zero {
                r.toffolis = 0;
            }
            match case {
                0 => lanes[0].states = 0,
                1 => lanes[0].states = 4,
                2 => lanes[0].levels = 0,
                3 => lanes[0].levels = 4,
                4 => lanes[0].distance = 4,
                5 => lanes[0].distance = 257,
                6 => r.data_distance = 2,
                7 => r.logical_qubits = 0,
                8 => r.model.injection_error = f64::NAN,
                _ => r.device.cycle_seconds = 0.,
            }
            r.lanes = &lanes;
            assert_eq!(
                het::estimate(&Ctx::new(), r).unwrap_err().code(),
                "INVALID_INPUT"
            );
        }
    }
    for lanes in [&[][..], &[LANES[0]; 5][..]] {
        assert_eq!(
            het::estimate(&Ctx::new(), request(lanes))
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    for case in 0..3 {
        let mut r = request(&LANES);
        match case {
            0 => r.toffolis = u64::MAX,
            1 => r.logical_qubits = u64::MAX / 100,
            _ => r.device.cycle_seconds = f64::MAX,
        }
        let ctx = Ctx::new();
        assert_eq!(het::estimate(&ctx, r).unwrap_err().code(), "NUMERIC");
        assert_eq!(ctx.memory().used(), 0);
    }
}
