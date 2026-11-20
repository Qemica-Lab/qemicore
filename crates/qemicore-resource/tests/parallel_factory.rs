//! Independent retry distributions and barrier-schedule physical bookkeeping.
use qemicore_common::{
    ctx::Ctx,
    schema::result::{FactoryInfo, FactoryResources},
};
use qemicore_resource::{
    Device, SurfaceCode,
    factory::{
        self, Settings,
        parallel::{self, Estimate, Resources},
    },
};

fn resources(estimate: Estimate) -> Resources {
    match estimate {
        Estimate::Estimated { resources, model } => {
            assert!(model.contains(parallel::METHOD));
            assert!(model.contains("not runtime quantiles"));
            assert!(model.contains("Excludes routing"));
            resources
        }
        Estimate::Unavailable { reason, .. } => panic!("{reason}"),
    }
}

fn noiseless() -> Device {
    Device {
        error_rate: 0.,
        cycle_seconds: 1e-6,
    }
}

#[test]
fn noiseless_barriers_have_hand_counted_space_time_and_no_wasted_states() {
    for factories in 1..=4 {
        let r = resources(
            factory::estimate_parallel(
                &Ctx::new(),
                SurfaceCode::default(),
                noiseless(),
                10,
                2,
                Settings {
                    injection_error: 0.,
                    ..Settings::default()
                },
                factories,
            )
            .unwrap(),
        );
        assert_eq!(
            (r.factories, r.levels, r.distance, r.t_states),
            (factories, 1, 3, 8)
        );
        assert_eq!(
            (r.data_tiles, r.factory_tiles, r.buffer_tiles),
            (11, 11 * u64::from(factories), 4)
        );
        assert_eq!(r.total_qubits, (15 + 11 * u64::from(factories)) * 18);
        let cycles = (2. * f64::from(4_u32.div_ceil(factories)) * 11. + 2.) * 3.;
        assert_eq!(r.expected_code_cycles.lower.to_bits(), cycles.to_bits());
        assert_eq!(r.expected_code_cycles.upper.to_bits(), cycles.to_bits());
        assert!((r.expected_seconds.upper - cycles * 1e-6).abs() < 1e-18);
        assert_eq!(r.expected_raw_states.to_bits(), 120_f64.to_bits());
        assert_eq!(r.total_failure_upper_estimate.to_bits(), 0_f64.to_bits());
        assert_eq!(
            r.level_profiles[0].variance_steps_per_output.to_bits(),
            0_f64.to_bits()
        );
    }
}

#[test]
fn one_factory_reproduces_every_serial_physical_number_without_changing_legacy_output() {
    for (qubits, toffolis, device, settings) in [
        (10, 0, Device::default(), Settings::default()),
        (
            10,
            2,
            noiseless(),
            Settings {
                injection_error: 0.,
                ..Settings::default()
            },
        ),
        (
            10,
            2,
            noiseless(),
            Settings {
                target_failure: 1e-12,
                ..Settings::default()
            },
        ),
        (100, 1_000_000_000, Device::default(), Settings::default()),
    ] {
        let ctx = Ctx::new();
        let legacy = factory::estimate(
            &ctx,
            SurfaceCode::default(),
            device,
            qubits,
            toffolis,
            settings,
        )
        .unwrap();
        let FactoryInfo::Estimated { resources: old, .. } = &legacy else {
            panic!("{legacy:?}")
        };
        let new = resources(
            factory::estimate_parallel(
                &ctx,
                SurfaceCode::default(),
                device,
                qubits,
                toffolis,
                settings,
                1,
            )
            .unwrap(),
        );
        assert_serial_resources(&new, old);
        assert_eq!(
            legacy,
            factory::estimate(
                &ctx,
                SurfaceCode::default(),
                device,
                qubits,
                toffolis,
                settings
            )
            .unwrap()
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn assert_serial_resources(new: &Resources, old: &FactoryResources) {
    assert_eq!(
        (new.levels, new.distance, new.t_states),
        (old.levels, old.distance, old.t_states)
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
    for (a, b) in [
        (new.expected_raw_states, old.expected_raw_states),
        (new.output_error, old.output_error),
        (
            new.magic_state_failure_estimate,
            old.magic_state_failure_estimate,
        ),
        (
            new.logical_failure_upper_estimate,
            old.logical_failure_estimate,
        ),
        (new.total_failure_upper_estimate, old.total_failure_estimate),
    ] {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert_eq!(
        new.level_profiles
            .iter()
            .map(|p| &p.protocol)
            .collect::<Vec<_>>(),
        old.level_profiles.iter().collect::<Vec<_>>()
    );
}

fn acceptance(p: f64) -> f64 {
    // Independent weight enumerator of the four-check kernel, not the runtime
    // syndrome DP. Its 2048 accepted binary patterns are enumerated in factory.rs.
    [
        1., 0., 0., 35., 105., 168., 280., 435., 435., 280., 168., 105., 35., 0., 0., 1.,
    ]
    .into_iter()
    .enumerate()
    .map(|(w, n)| {
        let w = i32::try_from(w).unwrap();
        n * p.powi(w) * (1. - p).powi(15 - w)
    })
    .sum()
}

fn exact_one_level_barrier(a: f64, factories: u32) -> f64 {
    // E[max lane attempt counts] = sum_n [1 - product_i Pr(T_i <= n)].
    // A lane with m states has a negative-binomial(m,a) attempt count.
    // Fixed finite summation is sufficient here: a>=0.2, and n=1000 has
    // exponentially negligible remaining tail (far below the 2e-10 gate).
    let mut cdf = [0.; 4];
    let mut probability = [0.; 4];
    let mut expectation = 0.;
    for n in 0_u32..1000 {
        for lane in 0..factories {
            let m = 4 / factories + u32::from(lane < 4 % factories);
            let i = usize::try_from(lane).unwrap();
            if n == m {
                probability[i] = a.powi(i32::try_from(m).unwrap());
            } else if n > m {
                probability[i] *= f64::from(n - 1) / f64::from(n - m) * (1. - a);
            }
            cdf[i] += probability[i];
        }
        expectation += 1.
            - cdf[..usize::try_from(factories).unwrap()]
                .iter()
                .product::<f64>();
    }
    11. * expectation
}

#[test]
fn independent_negative_binomial_distributions_lie_inside_expected_time_bounds() {
    for p in [0., 0.001, 0.01, 0.1] {
        let a = acceptance(p);
        assert!(a >= 0.2);
        for factories in 1..=4 {
            let r = resources(
                factory::estimate_parallel(
                    &Ctx::new(),
                    SurfaceCode::default(),
                    noiseless(),
                    10,
                    1,
                    Settings {
                        injection_error: p,
                        target_failure: 0.49,
                        max_levels: 1,
                        ..Settings::default()
                    },
                    factories,
                )
                .unwrap(),
            );
            let profile = &r.level_profiles[0];
            let exact = exact_one_level_barrier(a, factories);
            let bounds = profile.four_state_steps;
            assert!(
                exact >= bounds.lower - 2e-10,
                "p={p}, f={factories}, exact={exact}, {bounds:?}"
            );
            assert!(
                exact <= bounds.upper + 2e-10,
                "p={p}, f={factories}, exact={exact}, {bounds:?}"
            );
            assert!((profile.variance_steps_per_output - 121. * (1. - a) / (a * a)).abs() < 2e-10);
            if p.to_bits() == 0.001_f64.to_bits() && factories > 1 {
                assert!(exact > bounds.lower + 1e-8); // stragglers are real
                assert!(bounds.upper < 4. * profile.protocol.expected_steps_per_output);
            }
        }
    }
}

#[test]
fn recursive_variance_includes_child_noise_and_whole_attempt_rejection() {
    let settings = Settings {
        target_failure: 1e-12,
        ..Settings::default()
    };
    for factories in 1..=4 {
        let r = resources(
            factory::estimate_parallel(
                &Ctx::new(),
                SurfaceCode::default(),
                noiseless(),
                10,
                2,
                settings,
                factories,
            )
            .unwrap(),
        );
        assert_eq!(r.levels, 2);
        assert_eq!(r.buffer_tiles, 15 * u64::from(factories) + 4);
        let a = acceptance(settings.injection_error);
        let b = acceptance(r.level_profiles[1].protocol.input_error);
        let attempt_mean = 15. * 11. / a + 11.;
        let attempt_variance = 15. * 121. * (1. - a) / (a * a);
        let expected = attempt_variance / b + attempt_mean.powi(2) * (1. - b) / (b * b);
        assert!((r.level_profiles[1].variance_steps_per_output - expected).abs() < 2e-9);
        assert!((r.expected_raw_states - 8. * 225. / a / b).abs() < 2e-9);
        assert!(r.level_profiles[1].variance_steps_per_output > attempt_variance);
    }
}

#[test]
fn distance_uses_all_reserved_tiles_and_the_upper_expected_idle_time() {
    let code = SurfaceCode::default();
    let device = Device::default();
    for factories in 1..=4 {
        let r = resources(
            factory::estimate_parallel(
                &Ctx::new(),
                code,
                device,
                100,
                1_000_000_000,
                Settings::default(),
                factories,
            )
            .unwrap(),
        );
        let tiles = (r.data_tiles + r.factory_tiles + r.buffer_tiles) as f64;
        let noise = |d: u32| {
            code.prefactor * (device.error_rate / code.threshold).powf(f64::from(d + 1) / 2.)
        };
        assert_eq!(
            r.logical_failure_upper_estimate.to_bits(),
            (tiles * r.expected_code_cycles.upper * noise(r.distance)).to_bits()
        );
        assert!(r.total_failure_upper_estimate <= r.target_failure);
        assert!(r.expected_code_cycles.lower <= r.expected_code_cycles.upper);
        if r.distance > 3 {
            let cycles =
                r.expected_code_cycles.upper * f64::from(r.distance - 2) / f64::from(r.distance);
            assert!(
                r.magic_state_failure_estimate + tiles * cycles * noise(r.distance - 2)
                    > r.target_failure
            );
        }
    }
}

#[test]
fn invalid_infeasible_overflow_zero_work_and_cancellation_remain_distinct() {
    let ctx = Ctx::new();
    for factories in [0, 5, u32::MAX] {
        assert_eq!(
            factory::estimate_parallel(
                &ctx,
                SurfaceCode::default(),
                Device::default(),
                10,
                1,
                Settings::default(),
                factories
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
    }
    for (qubits, toffolis, device) in [
        (u64::MAX, 1, noiseless()),
        (10, u64::MAX, noiseless()),
        (
            10,
            1,
            Device {
                cycle_seconds: f64::MAX,
                ..noiseless()
            },
        ),
    ] {
        assert_eq!(
            factory::estimate_parallel(
                &ctx,
                SurfaceCode::default(),
                device,
                qubits,
                toffolis,
                Settings::default(),
                4
            )
            .unwrap_err()
            .code(),
            "NUMERIC"
        );
    }
    for (device, settings) in [
        (
            Device {
                error_rate: 0.01,
                ..Device::default()
            },
            Settings::default(),
        ),
        (
            Device::default(),
            Settings {
                max_levels: 1,
                target_failure: 1e-20,
                ..Settings::default()
            },
        ),
    ] {
        assert!(matches!(
            factory::estimate_parallel(&ctx, SurfaceCode::default(), device, 10, 1, settings, 4)
                .unwrap(),
            Estimate::Unavailable { .. }
        ));
    }
    assert_zero_work_and_cancellation(&ctx);
}

fn assert_zero_work_and_cancellation(ctx: &Ctx) {
    let zero = resources(
        factory::estimate_parallel(
            ctx,
            SurfaceCode::default(),
            Device::default(),
            10,
            0,
            Settings::default(),
            4,
        )
        .unwrap(),
    );
    assert_eq!(
        (
            zero.factories,
            zero.levels,
            zero.factory_tiles,
            zero.buffer_tiles,
            zero.t_states
        ),
        (0, 0, 0, 0, 0)
    );
    assert_eq!(zero.expected_seconds.lower.to_bits(), 0_f64.to_bits());
    assert_eq!(zero.expected_seconds.upper.to_bits(), 0_f64.to_bits());
    assert!(zero.level_profiles.is_empty());
    ctx.cancel_token().cancel();
    assert_eq!(
        factory::estimate_parallel(
            ctx,
            SurfaceCode::default(),
            Device::default(),
            10,
            1,
            Settings::default(),
            4
        )
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn concurrent_calls_keep_all_model_and_resource_bits_identical() {
    let run = || {
        factory::estimate_parallel(
            &Ctx::new(),
            SurfaceCode::default(),
            Device::default(),
            100,
            1_000_000_000,
            Settings::default(),
            4,
        )
        .unwrap()
    };
    let expected = run();
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let jobs = (0..workers).map(|_| scope.spawn(run)).collect::<Vec<_>>();
            for job in jobs {
                assert_eq!(job.join().unwrap(), expected);
            }
        });
    }
}
