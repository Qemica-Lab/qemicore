//! Integer-defined orbital preparation: algebraic oracles and admission lifetime.
use qemicore_common::ctx::{Ctx, Progress, ProgressSink};
use qemicore_resource::{
    budget::active_subspace::determinants::transformed::factorized::orbital, encoding::givens,
};
use std::sync::Arc;

fn contains([lo, hi]: [f64; 2], x: f64) {
    assert!(lo <= x && x <= hi, "{x:e} outside [{lo:e}, {hi:e}]");
}

#[test]
#[allow(clippy::float_cmp)] // Exact cardinal values, treating both signed zeros as zero.
fn cardinal_controls_are_exact_at_every_width() {
    let ctx = Ctx::new();
    for bits in 3..=64 {
        let quarter = 1_i128 << (bits - 2);
        for (numerator, expected) in [
            (-2 * quarter, [-1., 0.]),
            (-quarter, [0., -1.]),
            (0, [1., 0.]),
            (quarter, [0., 1.]),
            (2 * quarter, [-1., 0.]),
        ] {
            let e = orbital::run(&ctx, &[numerator], bits).unwrap();
            assert_eq!(e.bits(), bits);
            assert_eq!(e.numerators(), &[numerator]);
            assert_eq!(e.orbitals(), 2);
            for (v, x) in e.components().iter().zip(expected) {
                assert_eq!(*v, [x, x]);
            }
            for p in 0..2 {
                for q in 0..2 {
                    let x = expected[p] * expected[q];
                    assert_eq!(e.projector()[2 * p + q], [x, x]);
                }
            }
        }
        let e = orbital::run(&ctx, &[], bits).unwrap();
        assert_eq!(e.components(), &[[1., 1.]]);
        assert_eq!(e.projector(), &[[1., 1.]]);
    }
    assert_eq!(ctx.memory().used(), 0);
}

// Compare the EXACT square of a positive binary64 number with 2^-power.
// The small fixture exponents fit both integer sides in u128. This oracle
// uses no rounded sqrt, trigonometry or floating product as proof.
fn square_order(x: f64, power: u32) -> std::cmp::Ordering {
    assert!(x.is_finite() && x > 0. && x < 2.);
    let b = x.to_bits();
    let exponent = i32::try_from((b >> 52) & 2047).unwrap() - 1023 - 52;
    let mantissa = u128::from((b & ((1_u64 << 52) - 1)) | (1_u64 << 52));
    let shift = u32::try_from(-2 * exponent - i32::try_from(power).unwrap()).unwrap();
    assert!(shift < 128);
    (mantissa * mantissa).cmp(&(1_u128 << shift))
}

fn radical(interval: [f64; 2], sign: f64, power: u32) {
    let [lo, hi] = if sign < 0. {
        [-interval[1], -interval[0]]
    } else {
        interval
    };
    assert!(square_order(lo, power).is_le());
    assert!(square_order(hi, power).is_ge());
    assert!(hi - lo < 2e-12);
}

#[test]
fn eighth_turns_and_projectors_have_exact_algebraic_witnesses() {
    let ctx = Ctx::new();
    for bits in [3, 4, 8, 32, 53, 64] {
        let eighth = 1_i128 << (bits - 3);
        for (multiple, signs) in [
            (-3, [-1., -1.]),
            (-1, [1., -1.]),
            (1, [1., 1.]),
            (3, [-1., 1.]),
        ] {
            let e = orbital::run(&ctx, &[multiple * eighth], bits).unwrap();
            for (v, sign) in e.components().iter().zip(signs) {
                radical(*v, sign, 1);
            }
            for p in 0..2 {
                for q in 0..2 {
                    contains(e.projector()[2 * p + q], signs[p] * signs[q] * 0.5);
                }
            }
        }
    }
}

#[test]
fn sequential_planes_match_exact_radicals_through_eight_components() {
    let ctx = Ctx::new();
    for n in 1..=8 {
        let nums: Vec<_> = (0..n - 1)
            .map(|i| if i % 2 == 0 { 1 } else { -1 })
            .collect();
        let e = orbital::run(&ctx, &nums, 3).unwrap();
        let mut sign = 1.;
        let mut powers = Vec::new();
        let mut signs = Vec::new();
        for p in 0..n {
            if p > 0 {
                sign *= if nums[p - 1] < 0 { -1. } else { 1. };
            }
            let power = u32::try_from((p + 1).min(n - 1)).unwrap();
            radical(e.components()[p], sign, power);
            powers.push(power);
            signs.push(sign);
        }
        for p in 0..n {
            for q in 0..n {
                let v = e.projector()[n * p + q];
                radical(v, signs[p] * signs[q], powers[p] + powers[q]);
                assert_eq!(
                    v.map(f64::to_bits),
                    e.projector()[n * q + p].map(f64::to_bits)
                );
            }
        }
        let (mut lo, mut hi) = (0_f64, 0_f64);
        for p in 0..n {
            lo = (lo + e.projector()[n * p + p][0]).next_down();
            hi = (hi + e.projector()[n * p + p][1]).next_up();
        }
        contains([lo, hi], 1.);
    }
}

// Independent radical oracle: halve an angle by positive sqrt and division.
// Uses only correctly rounded IEEE elementary operations with outward steps,
// not pi, inverse trig, Taylor series or the production interval helper.
fn halve(sin: [f64; 2], cos: [f64; 2]) -> ([f64; 2], [f64; 2]) {
    let cos = [
        (((1. + cos[0]).next_down() * 0.5).next_down().sqrt()).next_down(),
        (((1. + cos[1]).next_up() * 0.5).next_up().sqrt()).next_up(),
    ];
    let sin = [
        (sin[0] / (2. * cos[1]).next_up()).next_down(),
        (sin[1] / (2. * cos[0]).next_down()).next_up(),
    ];
    (sin, cos)
}

#[test]
fn nested_half_angle_radicals_check_non_eighth_turns_and_reflections() {
    let ctx = Ctx::new();
    let (mut sin, mut cos) = ([1., 1.], [0., 0.]);
    for bits in 3..=7 {
        (sin, cos) = halve(sin, cos);
        for width in [bits, 32, 64] {
            let numerator = 1_i128 << (width - bits);
            let quarter = 1_i128 << (width - 2);
            for (num, expected) in [
                (numerator, [cos, sin]),
                (-numerator, [cos, [-sin[1], -sin[0]]]),
                (quarter - numerator, [sin, cos]),
                (quarter + numerator, [[-sin[1], -sin[0]], cos]),
            ] {
                let e = orbital::run(&ctx, &[num], width).unwrap();
                for (got, oracle) in e.components().iter().zip(expected) {
                    contains(*got, oracle[0]);
                    contains(*got, oracle[1]);
                }
            }
        }
    }
}

#[test]
fn tiny_angles_near_cardinals_do_not_lose_integer_controls() {
    let ctx = Ctx::new();
    for bits in [8, 32, 53, 54, 63, 64] {
        let quarter = 1_i128 << (bits - 2);
        let denominator = 2_f64.powi(i32::try_from(bits).unwrap());
        // Elementary 3<pi<22/7 and sin(x)>x-x^3/6 imply these strict
        // dyadic bounds for the smallest positive angle at all these widths.
        for sign in [-1_i128, 1] {
            let e = orbital::run(&ctx, &[sign], bits).unwrap();
            let v = e.components()[1];
            let [lo, hi] = if sign < 0 { [-v[1], -v[0]] } else { v };
            assert!(lo > 5. / denominator && hi < 7. / denominator);
            assert!(hi - lo < 1e-12 / denominator);
            for numerator in [quarter - 1, quarter + 1, 2 * quarter - 1] {
                let e = orbital::run(&ctx, &[sign * numerator], bits).unwrap();
                assert_eq!(e.numerators(), &[sign * numerator]);
                let small = e.components()[usize::from(numerator > quarter + 1)];
                assert!(small[0].abs().max(small[1].abs()) < 7. / denominator);
                assert!(small[0] > 0. || small[1] < 0.);
            }
        }
    }
}

#[test]
fn exhaustive_small_registers_match_independent_point_sanity_checks() {
    let ctx = Ctx::new();
    for bits in 3..=9 {
        let half = 1_i128 << (bits - 1);
        for numerator in -half..=half {
            let e = orbital::run(&ctx, &[numerator], bits).unwrap();
            let theta = std::f64::consts::PI * numerator as f64 / half as f64;
            // This is a secondary numerical sanity check, NOT a rigorous
            // oracle: libm's rounded cardinal residual is not exactly zero.
            for (v, point) in e.components().iter().zip([theta.cos(), theta.sin()]) {
                assert!(v[0] <= v[1] && v[0] >= -1. && v[1] <= 1.);
                assert!(v[1] - v[0] < 2e-12);
                assert!(point >= v[0] - 2e-15 && point <= v[1] + 2e-15);
            }
        }
    }
}

#[test]
fn native_givens_controls_are_accepted_without_using_point_reconstruction() {
    let ctx = Ctx::new();
    for vector in [&[0.3, -0.5, 0.7][..], &[1., 1.][..], &[-1., 0.][..]] {
        for bits in [3, 16, 53, 64] {
            let original = givens::prepare(&ctx, vector, bits).unwrap();
            let nums: Vec<_> = original.rotations().iter().map(|r| r.numerator).collect();
            let e = orbital::run(&ctx, &nums, bits).unwrap();
            for (v, point) in e.components().iter().zip(original.encoded()) {
                assert!(*point >= v[0] - 2e-15 && *point <= v[1] + 2e-15);
            }
        }
    }
}

#[test]
fn invalid_controls_and_dimensions_refuse_without_a_charge() {
    let ctx = Ctx::new();
    for n in [0, 9, usize::MAX] {
        assert!(orbital::workspace_bytes(n).is_err());
    }
    for bits in [0, 1, 2, 65, u32::MAX] {
        assert!(orbital::run(&ctx, &[0], bits).is_err());
    }
    for bits in [3, 32, 64] {
        let half = 1_i128 << (bits - 1);
        for num in [-half - 1, half + 1, i128::MIN, i128::MAX] {
            assert!(orbital::run(&ctx, &[num], bits).is_err());
        }
    }
    assert!(orbital::run(&ctx, &[0; 8], 3).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_short_occupied_and_retained_output_admission() {
    for n in 1..=8 {
        let nums = vec![1; n - 1];
        let quote = orbital::workspace_bytes(n).unwrap();
        let ctx = Ctx::new().with_memory_limit(quote);
        let evidence = orbital::run(&ctx, &nums, 8).unwrap();
        assert_eq!(ctx.memory().used(), quote);
        assert_eq!(
            orbital::run(&ctx, &nums, 8).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        drop(evidence);
        assert_eq!(ctx.memory().used(), 0);
        let owner = ctx.reserve_memory(1).unwrap();
        assert_eq!(
            orbital::run(&ctx, &nums, 8).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        drop(owner);
        assert_eq!(ctx.memory().used(), 0);
        let short = Ctx::new().with_memory_limit(quote - 1);
        assert_eq!(
            orbital::run(&short, &nums, 8).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
    }
}

struct Cancel(Ctx, &'static str);
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.1) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn live_cancellation_at_every_stage_releases_retained_and_scratch_quota() {
    for stage in [
        "orbital_enclosure_validate",
        "orbital_enclosure_pi",
        "orbital_enclosure_rotations",
        "orbital_enclosure_projector",
        "orbital_enclosure_publish",
    ] {
        let ctx = Ctx::new().with_memory_limit(orbital::workspace_bytes(8).unwrap());
        let live = ctx
            .clone()
            .with_progress(Arc::new(Cancel(ctx.clone(), stage)));
        assert_eq!(
            orbital::run(&live, &[1; 7], 64).unwrap_err().code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert_eq!(orbital::run(&ctx, &[1], 3).unwrap_err().code(), "CANCELLED");
}

#[test]
fn endpoint_bits_are_identical_at_one_two_and_eight_workers() {
    let run = || {
        let ctx = Ctx::new();
        let mut all = Vec::new();
        for bits in [3, 8, 32, 53, 64] {
            let eighth = 1_i128 << (bits - 3);
            let e = orbital::run(
                &ctx,
                &[eighth, -eighth, 1, -1, 2 * eighth, 3 * eighth, -3 * eighth],
                bits,
            )
            .unwrap();
            all.extend(
                e.components()
                    .iter()
                    .chain(e.projector())
                    .flatten()
                    .map(|x| x.to_bits()),
            );
        }
        assert_eq!(ctx.memory().used(), 0);
        all
    };
    let baseline = run();
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..workers).map(|_| scope.spawn(run)).collect();
            for job in jobs {
                assert_eq!(job.join().unwrap(), baseline);
            }
        });
    }
}
