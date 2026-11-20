//! Independent protocol arithmetic and native factory scheduling checks.
use qemicore_common::{
    ctx::Ctx,
    schema::result::{FactoryInfo, FactoryResources},
};
use qemicore_resource::{
    Device, SurfaceCode,
    factory::{self, Settings},
};

fn resources(out: FactoryInfo) -> FactoryResources {
    match out {
        FactoryInfo::Estimated { resources, .. } => resources,
        other @ (FactoryInfo::Unavailable { .. } | FactoryInfo::Cultivated { .. }) => {
            panic!("expected a feasible factory: {other:?}")
        }
    }
}

#[test]
fn ideal_probabilities_match_all_32768_error_patterns() {
    let ctx = Ctx::new();
    let mut accepted = [0_u32; 16];
    for mask in 0_u32..(1 << 15) {
        let mut syndrome = 0;
        for bit in 0..15 {
            if mask & (1 << bit) != 0 {
                syndrome ^= bit + 1;
            }
        }
        if syndrome == 0 {
            accepted[mask.count_ones() as usize] += 1;
        }
    }
    assert_eq!(
        accepted,
        [
            1, 0, 0, 35, 105, 168, 280, 435, 435, 280, 168, 105, 35, 0, 0, 1
        ]
    );
    for p in [0.0_f64, 1e-8, 1e-4, 0.001, 0.01, 0.1, 0.5] {
        let mut good = 0.0;
        let mut bad = 0.0;
        for weight in 0_i32..=15 {
            let term = f64::from(accepted[usize::try_from(weight).unwrap()])
                * p.powi(weight)
                * (1.0 - p).powi(15 - weight);
            if weight % 2 == 0 {
                good += term;
            } else {
                bad += term;
            }
        }
        let got = factory::fifteen_to_one(&ctx, p).unwrap();
        assert!((got.acceptance - (good + bad)).abs() < 2e-15);
        let expected = bad / (good + bad);
        assert!((got.output_error - expected).abs() <= 3e-15 * expected.max(1e-100));
    }
    let small = factory::fifteen_to_one(&ctx, 1e-8).unwrap();
    assert!((small.output_error / 35e-24 - 1.0).abs() < 1e-6);
    assert!((small.acceptance - (1.0 - 15e-8)).abs() < 2e-14);
}

#[test]
fn a_noiseless_one_level_schedule_has_hand_counted_space_and_time() {
    let r = resources(
        factory::estimate(
            &Ctx::new(),
            SurfaceCode::default(),
            Device {
                error_rate: 0.0,
                cycle_seconds: 1e-6,
            },
            10,
            2,
            Settings {
                injection_error: 0.0,
                ..Settings::default()
            },
        )
        .unwrap(),
    );
    assert_eq!((r.levels, r.distance, r.t_states), (1, 3, 8));
    assert_eq!((r.data_tiles, r.factory_tiles, r.buffer_tiles), (11, 11, 4));
    assert_eq!(r.total_qubits, 26 * 18);
    assert_eq!(
        r.total_qubits,
        r.data_qubits + r.factory_qubits + r.buffer_qubits
    );
    assert!((r.expected_code_cycles - (8.0 * 11.0 + 2.0) * 3.0).abs() < 1e-12);
    assert!((r.expected_seconds - 270e-6).abs() < 1e-18);
    assert!((r.expected_raw_states - 120.0).abs() < 1e-12);
    assert_eq!(r.total_failure_estimate.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn concatenation_includes_rejected_children_and_storage() {
    let ctx = Ctx::new();
    let settings = Settings {
        target_failure: 1e-12,
        ..Settings::default()
    };
    let r = resources(
        factory::estimate(
            &ctx,
            SurfaceCode::default(),
            Device {
                error_rate: 0.0,
                cycle_seconds: 1e-6,
            },
            10,
            2,
            settings,
        )
        .unwrap(),
    );
    assert_eq!(r.levels, 2);
    assert_eq!(r.buffer_tiles, 19);
    let a = factory::fifteen_to_one(&ctx, settings.injection_error).unwrap();
    let b = factory::fifteen_to_one(&ctx, a.output_error).unwrap();
    let steps = (15.0 * 11.0 / a.acceptance + 11.0) / b.acceptance;
    assert!((r.expected_code_cycles - (8.0 * steps + 2.0) * 3.0).abs() < 1e-10);
    assert!((r.expected_raw_states - 8.0 * 225.0 / a.acceptance / b.acceptance).abs() < 1e-10);
    assert!(r.expected_raw_states > 8.0 * 225.0);
    assert!(r.total_failure_estimate <= settings.target_failure);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn distance_accounts_for_all_tiles_and_factory_waits_and_is_minimal() {
    let ctx = Ctx::new();
    let code = SurfaceCode::default();
    let device = Device::default();
    for (qubits, toffolis) in [
        (10, 1000),
        (100, 1_000_000_000),
        (10_000, 1_000_000_000_000),
    ] {
        let r = resources(
            factory::estimate(&ctx, code, device, qubits, toffolis, Settings::default()).unwrap(),
        );
        let tiles = r.data_tiles + r.factory_tiles + r.buffer_tiles;
        #[expect(clippy::cast_precision_loss, reason = "physical cost model count")]
        let tile_count = tiles as f64;
        let rate =
            |d| code.prefactor * (device.error_rate / code.threshold).powf(f64::from(d + 1) / 2.0);
        assert!(
            (r.logical_failure_estimate - tile_count * r.expected_code_cycles * rate(r.distance))
                .abs()
                < 1e-15
        );
        assert!(r.total_failure_estimate <= r.target_failure);
        if r.distance > 3 {
            let smaller_cycles =
                r.expected_code_cycles * f64::from(r.distance - 2) / f64::from(r.distance);
            assert!(
                tile_count * smaller_cycles * rate(r.distance - 2) + r.magic_state_failure_estimate
                    > r.target_failure
            );
        }
        assert!(r.expected_factory_seconds > 0.9 * r.expected_seconds);
    }
}

#[test]
fn equality_at_the_failure_target_is_feasible_without_circuit_faults() {
    let ctx = Ctx::new();
    let p = 0.001;
    let target = 4.0 * factory::fifteen_to_one(&ctx, p).unwrap().output_error;
    let r = resources(
        factory::estimate(
            &ctx,
            SurfaceCode::default(),
            Device {
                error_rate: 0.0,
                ..Device::default()
            },
            10,
            1,
            Settings {
                injection_error: p,
                target_failure: target,
                max_levels: 1,
                ..Settings::default()
            },
        )
        .unwrap(),
    );
    assert_eq!((r.levels, r.distance), (1, 3));
    assert_eq!(r.total_failure_estimate.to_bits(), target.to_bits());
}

#[test]
fn limits_above_threshold_and_zero_work_are_explicit() {
    let ctx = Ctx::new();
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
                target_failure: 1e-12,
                ..Settings::default()
            },
        ),
        (
            Device::default(),
            Settings {
                max_distance: 3,
                ..Settings::default()
            },
        ),
    ] {
        assert!(matches!(
            factory::estimate(
                &ctx,
                SurfaceCode::default(),
                device,
                100,
                1_000_000,
                settings
            )
            .unwrap(),
            FactoryInfo::Unavailable { .. }
        ));
    }
    let zero = resources(
        factory::estimate(
            &ctx,
            SurfaceCode::default(),
            Device::default(),
            10,
            0,
            Settings::default(),
        )
        .unwrap(),
    );
    assert_eq!(
        (
            zero.levels,
            zero.t_states,
            zero.factory_qubits,
            zero.buffer_qubits
        ),
        (0, 0, 0, 0)
    );
    assert_eq!(zero.expected_seconds.to_bits(), 0.0_f64.to_bits());
    assert!(zero.level_profiles.is_empty());
}

#[test]
fn invalid_devices_and_physical_overflow_are_refused() {
    let ctx = Ctx::new();
    for (code, device, qubits) in [
        (
            SurfaceCode {
                prefactor: 0.0,
                ..SurfaceCode::default()
            },
            Device::default(),
            10,
        ),
        (
            SurfaceCode {
                threshold: f64::NAN,
                ..SurfaceCode::default()
            },
            Device::default(),
            10,
        ),
        (
            SurfaceCode::default(),
            Device {
                cycle_seconds: 0.0,
                ..Device::default()
            },
            10,
        ),
        (
            SurfaceCode::default(),
            Device {
                error_rate: f64::NAN,
                ..Device::default()
            },
            10,
        ),
        (SurfaceCode::default(), Device::default(), 0),
    ] {
        assert_eq!(
            factory::estimate(&ctx, code, device, qubits, 1, Settings::default())
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    for (device, qubits) in [
        (
            Device {
                error_rate: 0.0,
                cycle_seconds: f64::MAX,
            },
            10,
        ),
        (
            Device {
                error_rate: 0.0,
                ..Device::default()
            },
            u64::MAX / 2,
        ),
    ] {
        assert_eq!(
            factory::estimate(
                &ctx,
                SurfaceCode::default(),
                device,
                qubits,
                1,
                Settings::default()
            )
            .unwrap_err()
            .code(),
            "NUMERIC"
        );
    }
}

#[test]
fn invalid_probabilities_and_search_limits_are_refused() {
    let ctx = Ctx::new();
    for p in [-1.0, 0.6, f64::NAN, f64::INFINITY] {
        assert_eq!(
            factory::fifteen_to_one(&ctx, p).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    for settings in [
        Settings {
            target_failure: 0.0,
            ..Settings::default()
        },
        Settings {
            injection_error: f64::NAN,
            ..Settings::default()
        },
        Settings {
            max_levels: 9,
            ..Settings::default()
        },
        Settings {
            max_distance: 4,
            ..Settings::default()
        },
        Settings {
            toffoli_steps: 0,
            ..Settings::default()
        },
    ] {
        assert_eq!(
            factory::estimate(
                &ctx,
                SurfaceCode::default(),
                Device::default(),
                10,
                10,
                settings
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
    }
}

#[test]
fn count_overflow_and_cancellation_are_refused() {
    let ctx = Ctx::new();
    assert_eq!(
        factory::estimate(
            &ctx,
            SurfaceCode::default(),
            Device::default(),
            10,
            u64::MAX,
            Settings::default()
        )
        .unwrap_err()
        .code(),
        "NUMERIC"
    );
    assert_eq!(
        factory::estimate(
            &ctx,
            SurfaceCode::default(),
            Device::default(),
            u64::MAX,
            1,
            Settings::default()
        )
        .unwrap_err()
        .code(),
        "NUMERIC"
    );
    ctx.cancel_token().cancel();
    assert_eq!(
        factory::estimate(
            &ctx,
            SurfaceCode::default(),
            Device::default(),
            10,
            1,
            Settings::default()
        )
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
    assert_eq!(
        factory::fifteen_to_one(&ctx, 0.001).unwrap_err().code(),
        "CANCELLED"
    );
}
