//! The surface code's law against its own simulated memory experiment.
//!
//! No published number is compared here: the reference is this repository's
//! Pauli-frame simulator and union-find decoder (`qemicore_sim::memory`), and
//! the subject is how far the law the estimates use sits from it. The
//! values are deterministic for their seeds; the assertions are bands wide
//! enough for the sampling error of 10 000 shots, stated beside each.

use qemicore_common::ctx::Ctx;
use qemicore_resource::qec::simulated::{
    NoiseModel, Refinement, calibrate, calibrate_with, compare, compare_with,
};
use qemicore_resource::{Device, QecScheme, SurfaceCode};
use qemicore_sim::memory::Decoding;

fn device(error_rate: f64) -> Device {
    Device {
        error_rate,
        cycle_seconds: 1e-6,
    }
}

/// d = 3, three rounds, p = 1e-3: the law says 1e-3 per tile per cycle; the
/// simulated circuit, with no idle noise, sits below it, within a factor of
/// ten, and the law lies above the sampling interval.
#[test]
fn the_simulated_rate_at_distance_3_sits_below_the_quoted_law() {
    let ctx = Ctx::new();
    let out = compare(&ctx, SurfaceCode::default(), device(1e-3), 3, 3, 10_000, 1).unwrap();
    assert!((out.law - 1e-3).abs() < 1e-15, "{}", out.law);
    assert!(out.z.failures > 0 && out.x.failures > 0, "{out:?}");
    assert!(out.interval.0 <= out.simulated && out.simulated <= out.interval.1);
    assert!((0.1..1.0).contains(&out.ratio), "{out:?}");
    assert!(out.interval.1 < out.law, "{out:?}");
    assert!(out.model.contains("union-find"), "{}", out.model);
}

/// Two distances at p = 3e-3 fix both constants. The fitted law passes
/// through both simulated rates exactly, and its threshold and prefactor
/// come out near the quoted ones (the simulated circuit and decoder differ
/// from the quoted ones', so only the order of magnitude is asserted).
#[test]
fn two_distances_calibrate_the_law() {
    let ctx = Ctx::new();
    let p = device(3e-3);
    let (fitted, [low, high]) =
        calibrate(&ctx, SurfaceCode::default(), p, [3, 5], 10_000, 5).unwrap();
    for c in [&low, &high] {
        let law = fitted.tile_cycle_error(p, c.distance).unwrap();
        assert!((law / c.simulated - 1.0).abs() < 1e-12, "{c:?}");
    }
    assert!((5e-3..5e-2).contains(&fitted.threshold), "{fitted:?}");
    assert!((1e-2..1.0).contains(&fitted.prefactor), "{fitted:?}");
    // The fitted scheme costs estimates like any other surface code.
    let physical = fitted.physical(device(1e-3), 100, 1e9, 0.01);
    assert!(physical.distance < 100, "{physical:?}");
    // Refusals: no failures to fit, and a device above the law's threshold.
    assert!(calibrate(&ctx, SurfaceCode::default(), device(1e-5), [3, 5], 100, 5).is_err());
    assert!(compare(&ctx, SurfaceCode::default(), device(2e-2), 3, 3, 10, 5).is_err());
    assert!(calibrate(&ctx, SurfaceCode::default(), p, [5, 3], 10, 5).is_err());
}

/// Idle noise moves the simulated rate across the law. Under SD6 — the same
/// circuit with a one-qubit depolarizing channel of strength p on every idle
/// qubit in every time step — d = 3 at p = 1e-3 measures 1.43e-3 per round
/// (86 failures in 2 × 20,000 shots, seed 5), 1.43 times the law's 1e-3,
/// whose value now lies just below the 95% interval (1.07e-3 to 1.93e-3);
/// without idle noise the circuit measures 3.7e-4, an interval wholly below
/// the law. The quoted constants sit between the two circuits: the law is
/// not conservative for SD6 at d = 3 with this decoder.
#[test]
fn idle_noise_moves_the_distance_3_rate_above_the_law() {
    let ctx = Ctx::new();
    let at = |noise| Refinement {
        noise,
        decoding: Decoding::Unweighted,
        shots: 20_000,
        seed: 5,
    };
    let code = SurfaceCode::default();
    let quiet = compare_with(&ctx, code, device(1e-3), 3, 3, at(NoiseModel::Uniform)).unwrap();
    let idle = compare_with(&ctx, code, device(1e-3), 3, 3, at(NoiseModel::Sd6)).unwrap();
    assert_eq!((quiet.z.failures, quiet.x.failures), (12, 10));
    assert_eq!((idle.z.failures, idle.x.failures), (43, 43));
    assert!(quiet.interval.1 < quiet.law, "{quiet:?}");
    assert!(idle.law < idle.interval.0, "{idle:?}");
    assert!((1.0..2.0).contains(&idle.ratio), "{idle:?}");
    assert!(idle.model.contains("on every idle qubit"), "{}", idle.model);
    // The default entry points are the uniform, unweighted refinement.
    let plain = compare(&ctx, code, device(1e-3), 3, 3, 20_000, 5).unwrap();
    assert_eq!(plain, quiet);
}

/// Weighting the decoder raises the calibrated threshold. At p = 3e-3, two
/// distances (3 and 5, d rounds each), 20,000 shots per basis, seed 5, the
/// same sampled shots decoded both ways:
///
/// | noise | decoder | d = 3 per round | d = 5 per round | fitted `p_th` |
/// |---|---|---|---|---|
/// | uniform | unweighted | 3.06e-3 | 1.06e-3 | 8.6e-3 |
/// | uniform | weighted | 2.42e-3 | 5.00e-4 | 1.45e-2 |
/// | SD6 | unweighted | 1.13e-2 | 4.47e-3 | 7.6e-3 |
/// | SD6 | weighted | 9.38e-3 | 2.86e-3 | 9.8e-3 |
///
/// The direction is Huang, Newman and Brown's (2020): weighting union-find
/// helps more as distance grows, so the two-distance threshold moves up. The
/// fitted constants are a two-point calibration of this circuit and decoder,
/// not thresholds in the sense of a crossing of many curves.
#[test]
fn weighting_the_decoder_raises_the_calibrated_threshold() {
    let ctx = Ctx::new();
    let p = device(3e-3);
    // d = 5 failures over both bases, unweighted then weighted.
    for (noise, failures) in [
        (NoiseModel::Uniform, [52 + 54, 25 + 25]),
        (NoiseModel::Sd6, [210 + 233, 152 + 133]),
    ] {
        let fit = |decoding| {
            calibrate_with(
                &ctx,
                SurfaceCode::default(),
                p,
                [3, 5],
                Refinement {
                    noise,
                    decoding,
                    shots: 20_000,
                    seed: 5,
                },
            )
            .unwrap()
        };
        let (plain, [_, plain_high]) = fit(Decoding::Unweighted);
        let (weighted, [_, weighted_high]) = fit(Decoding::Weighted);
        assert_eq!(
            [
                plain_high.z.failures + plain_high.x.failures,
                weighted_high.z.failures + weighted_high.x.failures
            ],
            failures,
            "{noise:?}"
        );
        assert!(weighted_high.simulated < plain_high.simulated, "{noise:?}");
        assert!(
            weighted.threshold > 1.2 * plain.threshold,
            "{noise:?}: {} against {}",
            weighted.threshold,
            plain.threshold
        );
    }
}
