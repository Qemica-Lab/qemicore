//! The surface-code law calibrated under the exact matching decoder.
//!
//! As `simulated_refinement.rs`: no published number is compared; the
//! reference is this repository's simulator, and the counts are
//! deterministic for their seeds.

use qemicore_common::ctx::Ctx;
use qemicore_resource::qec::simulated::{NoiseModel, Refinement, calibrate_with};
use qemicore_resource::{Device, SurfaceCode};
use qemicore_sim::memory::Decoding;

fn device(error_rate: f64) -> Device {
    Device {
        error_rate,
        cycle_seconds: 1e-6,
    }
}

fn fit(
    ctx: &Ctx,
    noise: NoiseModel,
    decoding: Decoding,
) -> (
    SurfaceCode,
    [qemicore_resource::qec::simulated::Comparison; 2],
) {
    calibrate_with(
        ctx,
        SurfaceCode::default(),
        device(3e-3),
        [3, 5],
        Refinement {
            noise,
            decoding,
            shots: 20_000,
            seed: 5,
        },
    )
    .unwrap()
}

/// The two-distance calibration of `simulated_refinement.rs` (p = 3e-3,
/// d = 3 and 5, d rounds, 20,000 shots per basis, seed 5) with the exact
/// matching decoder beside the union-find ones on the same shots:
///
/// | noise | decoder | d = 3 failures (Z+X) | d = 5 failures | fitted `p_th` |
/// |---|---|---|---|---|
/// | uniform | unweighted UF | 99+84 | 52+54 | 8.6e-3 |
/// | uniform | weighted UF | 88+57 | 25+25 | 1.45e-2 |
/// | uniform | matching | 87+61 | 26+26 | 1.43e-2 |
/// | SD6 | unweighted UF | 333+341 | 210+233 | 7.6e-3 |
/// | SD6 | weighted UF | 277+282 | 152+133 | 9.8e-3 |
/// | SD6 | matching | 268+281 | 148+126 | 1.00e-2 |
///
/// Matching and weighted union-find are within sampling error of each
/// other at these distances: under SD6 matching fails on 2% fewer shots at
/// d = 3 and 4% fewer at d = 5, under uniform noise on 2% and 4% more.
/// Both sit well below unweighted union-find. The fitted constants remain a
/// two-point calibration of this circuit and decoder, not a threshold in
/// the sense of a crossing of many curves.
#[test]
fn matching_calibrates_the_law_like_weighted_union_find() {
    let ctx = Ctx::new();
    for (noise, failures, range) in [
        (NoiseModel::Uniform, [87, 61, 26, 26], 1.3e-2..1.55e-2),
        (NoiseModel::Sd6, [268, 281, 148, 126], 9.5e-3..1.05e-2),
    ] {
        let (fitted, [low, high]) = fit(&ctx, noise, Decoding::Matching);
        assert_eq!(
            [
                low.z.failures,
                low.x.failures,
                high.z.failures,
                high.x.failures
            ],
            failures,
            "{noise:?}"
        );
        assert!(range.contains(&fitted.threshold), "{noise:?}: {fitted:?}");
        assert!(high.model.contains("exact minimum-weight perfect matching"));
        let (plain, [_, plain_high]) = fit(&ctx, noise, Decoding::Unweighted);
        assert!(high.simulated < plain_high.simulated, "{noise:?}");
        assert!(fitted.threshold > 1.2 * plain.threshold, "{noise:?}");
    }
}
