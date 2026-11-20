//! Exact dyadic and wide-rational witnesses supplement independent gate replay
//! in uniform_nested.rs. No point trigonometry is used as enclosure proof here.
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    schema::error_term::{ConfidenceBasis, TermKind},
};
use qemicore_resource::{
    budget::active_subspace::determinants::transformed::factorized::uniform::{
        self as enclosed, Control,
    },
    encoding::{alias, uniform},
};
use std::{cmp::Ordering, sync::Arc};

fn control(d: u64, n: u32, b: u32, k: Option<u64>) -> Control {
    Control {
        valid_states: d,
        index_bits: n,
        angle_bits: b,
        numerator: k,
    }
}
fn contains([lo, hi]: [f64; 2], x: f64) {
    assert!(
        0. <= lo && lo <= x && x <= hi && hi <= 1.,
        "{x} not in [{lo},{hi}]"
    );
    assert!(hi - lo < 3e-12);
}
fn exact(c: Control, failure: f64) {
    let ctx = Ctx::new();
    let e = enclosed::run(&ctx, c).unwrap();
    assert_eq!(e.control(), c);
    contains(e.failure(), failure);
    contains(e.success(), 1. - failure);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn all_valid_and_zero_defect_are_exact_across_widths() {
    for bits in 1..=64 {
        for n in [0, 1, 17, 52] {
            let e = enclosed::run(&Ctx::new(), control(1 << n, n, bits, None)).unwrap();
            assert_eq!(e.failure().map(f64::to_bits), [0; 2]);
            assert_eq!(e.success().map(f64::to_bits), [1_f64.to_bits(); 2]);
        }
        let e = enclosed::run(&Ctx::new(), control(1, 2, bits, Some(0))).unwrap();
        assert_eq!(e.failure().map(f64::to_bits), [0; 2]);
    }
}

#[test]
fn cardinal_and_eighth_turns_have_exact_dyadic_witnesses() {
    for bits in 1..=64 {
        exact(control(3, 2, bits, Some(0)), 1.);
        exact(control(1, 3, bits, Some(0)), 7. / 32.);
        exact(control(3, 2, bits, Some(1 << (bits - 1))), 1.);
        if bits >= 2 {
            exact(control(3, 2, bits, Some(1 << (bits - 2))), 0.25);
            exact(
                control((1 << 52) - 1, 52, bits, Some(1 << (bits - 2))),
                2_f64.powi(-52),
            );
            exact(
                control(1, 52, bits, Some(1 << (bits - 2))),
                1. - 2_f64.powi(-52),
            );
        }
        if bits >= 3 {
            exact(control(3, 2, bits, Some(1 << (bits - 3))), 1. / 16.);
            exact(control(3, 3, bits, Some(1 << (bits - 3))), 5. / 128.);
        }
    }
}

#[test]
fn native_controls_are_preserved_including_unreachable_and_large_predicates() {
    let ctx = Ctx::new();
    let tiny = control(1, 2, 64, Some(1));
    let e = enclosed::run(&ctx, tiny).unwrap();
    assert_eq!(e.control(), tiny);
    assert!(e.failure()[1] > 0. && e.failure()[1] < 1e-24);
    for (d, n) in [(1, 3), (3, 2), (7, 5), ((1 << 52) - 1, 52)] {
        for bits in [1, 2, 3, 8, 53, 64] {
            let p = uniform::prepare(&ctx, d, n, bits).unwrap();
            let c = Control::from_prepared(&p);
            assert_eq!(c.numerator, p.angle().map(|a| a.numerator));
            let e = enclosed::run(&ctx, c).unwrap();
            let [lo, hi] = e.failure();
            // Point output is only a sanity check, not an exact-real oracle.
            assert!(lo <= p.failure_probability() + 3e-13);
            assert!(hi >= p.failure_probability() - 3e-13);
            if (d, n) == (1, 3) {
                contains(e.failure(), 7. / 32.);
            }
        }
    }
}

// Compare binary64 endpoints with an EXACT u128 rational. Fixture products
// have at most 127 bits, so no floating quotient/product enters this oracle.
fn rational_order(x: f64, numerator: u128, denominator: u128) -> Ordering {
    if x == 0. {
        return 0_u128.cmp(&numerator);
    }
    assert!(x.is_finite() && x > 0. && x < 4.);
    let bits = x.to_bits();
    let exponent = i32::try_from((bits >> 52) & 2047).unwrap() - 1023 - 52;
    let mantissa = u128::from((bits & ((1_u64 << 52) - 1)) | (1_u64 << 52));
    let power = 1_u128
        .checked_shl(u32::try_from(-exponent).unwrap())
        .unwrap();
    mantissa
        .checked_mul(denominator)
        .unwrap()
        .cmp(&numerator.checked_mul(power).unwrap())
}

#[test]
fn wide_alias_probabilities_and_composed_bound_enclose_exact_rationals() {
    let ctx = Ctx::new();
    for bits in [1, 8, 53, 64] {
        let table = alias::build(&ctx, &[0.1, 0.7, 0.2], bits).unwrap();
        let root = control(3, 2, 3, Some(1)); // fr=1/16
        let conditional = [
            control(1, 3, 1, Some(0)), // f0=7/32
            control(3, 2, 2, Some(1)), // f1=1/4, squared envelope=3/2
            control(1, 0, 1, None),
        ];
        let e = enclosed::run_nested(&ctx, 1., root, &table, &conditional).unwrap();
        for (branch, &count) in e.branches().iter().zip(table.counts()) {
            assert!(rational_order(branch.probability[0], count, table.denominator()).is_le());
            assert!(rational_order(branch.probability[1], count, table.denominator()).is_ge());
        }
        let denominator = table.denominator();
        let numerator = 32 * denominator + 105 * table.counts()[0] + 360 * table.counts()[1];
        assert!(rational_order(e.operator_norm_upper_ha(), numerator, 256 * denominator).is_ge());
        assert!(
            (e.operator_norm_upper_ha() - numerator as f64 / (256 * denominator) as f64).abs()
                < 3e-12
        );
        assert_eq!(e.term().kind, TermKind::Numeric);
        assert_eq!(e.term().basis, ConfidenceBasis::Bound);
        assert_eq!(
            e.term().plus.to_bits(),
            e.operator_norm_upper_ha().to_bits()
        );
        assert!(e.term().source.unwrap().contains(enclosed::METHOD));
    }
}

#[test]
fn squared_branch_envelope_retains_both_nonmonotonic_extrema() {
    let ctx = Ctx::new();
    let table = alias::build(&ctx, &[0., 1.], 64).unwrap();
    let root = control(2, 1, 1, None);
    for (d, expected) in [(3, 1.5), (2, 2.), (1, 1.5)] {
        let e = enclosed::run_nested(
            &ctx,
            1.,
            root,
            &table,
            &[control(1, 0, 1, None), control(d, 2, 2, Some(1))],
        )
        .unwrap();
        let upper = e.branches()[1].operator_upper;
        assert!(upper >= expected && upper - expected < 3e-12);
    }
    let e = enclosed::run_nested(
        &ctx,
        1.,
        root,
        &table,
        &[control(1, 0, 1, None), control(3, 2, 1, Some(0))],
    )
    .unwrap();
    assert_eq!(e.branches()[1].operator_upper.to_bits(), 2_f64.to_bits());
    assert!(e.operator_norm_upper_ha() >= 2.);
}

#[test]
fn zero_weights_zero_scale_and_exact_preparations_stay_zero() {
    let ctx = Ctx::new();
    let table = alias::build(&ctx, &[1., 0.], 64).unwrap();
    let root = control(2, 1, 1, None);
    let exact = control(1, 0, 1, None);
    let failed = control(3, 2, 1, Some(0));
    for (lambda, conditional) in [
        (f64::MAX, [exact, failed]),
        (0., [failed, failed]),
        (1., [exact, exact]),
    ] {
        let e = enclosed::run_nested(&ctx, lambda, root, &table, &conditional).unwrap();
        assert_eq!(e.operator_norm_upper_ha().to_bits(), 0);
        assert_eq!(e.branches()[1].weighted_upper_ha.to_bits(), 0);
    }
}

#[test]
fn malformed_controls_row_binding_overflow_and_cancelled_inputs_refuse() {
    let ctx = Ctx::new();
    for c in [
        control(0, 1, 8, Some(0)),
        control(3, 1, 8, Some(0)),
        control(1, 53, 8, Some(0)),
        control(1, 1, 0, Some(0)),
        control(1, 1, 65, Some(0)),
        control(1, 1, 8, None),
        control(2, 1, 8, Some(0)),
        control(1, 1, 1, Some(2)),
    ] {
        assert!(enclosed::run(&ctx, c).is_err());
    }
    for rows in [0, 1026, usize::MAX] {
        assert!(enclosed::workspace_bytes(rows).is_err());
    }
    let table = alias::build(&ctx, &[1., 1., 1.], 64).unwrap();
    let root = control(3, 2, 1, Some(0));
    let cond = [control(1, 0, 1, None); 3];
    for lambda in [-1., f64::NAN, f64::INFINITY, f64::MAX] {
        assert!(enclosed::run_nested(&ctx, lambda, root, &table, &cond).is_err());
    }
    assert!(enclosed::run_nested(&ctx, 1., root, &table, &cond[..2]).is_err());
    assert!(enclosed::run_nested(&ctx, 1., control(2, 1, 1, None), &table, &cond).is_err());
    drop(table);
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(enclosed::run(&ctx, root).unwrap_err().code(), "CANCELLED");
}

#[test]
fn exact_short_occupied_and_maximum_retained_admission() {
    let owner = Ctx::new();
    let table = alias::build(&owner, &vec![1.; 1025], 64).unwrap();
    let root = Control::from_prepared(&uniform::prepare(&owner, 1025, 11, 64).unwrap());
    let cond = vec![control(3, 2, 3, Some(1)); 1025];
    let bytes = enclosed::workspace_bytes(1025).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let e = enclosed::run_nested(&ctx, 1., root, &table, &cond).unwrap();
    assert_eq!(e.branches().len(), 1025);
    assert_eq!(ctx.memory().used(), bytes);
    assert!(ctx.reserve_memory(1).is_err());
    drop(e);
    assert_eq!(ctx.memory().used(), 0);
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        enclosed::run_nested(&ctx, 1., root, &table, &cond)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        enclosed::run_nested(&short, 1., root, &table, &cond)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let bytes = enclosed::preparation_workspace_bytes().unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    enclosed::run(&ctx, root).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(
        enclosed::run(&Ctx::new().with_memory_limit(bytes - 1), root)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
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
fn every_live_stage_cancels_without_history_or_leaked_storage() {
    let owner = Ctx::new();
    let table = alias::build(&owner, &[1., 2., 3.], 64).unwrap();
    let c = control(3, 2, 3, Some(1));
    for stage in [
        "uniform_enclosure_validate",
        "uniform_enclosure_root",
        "uniform_enclosure_probability",
        "uniform_enclosure_conditional",
        "uniform_enclosure_accumulate",
        "uniform_enclosure_publish",
        "orbital_enclosure_validate",
        "orbital_enclosure_pi",
        "orbital_enclosure_rotations",
        "orbital_enclosure_projector",
        "orbital_enclosure_publish",
    ] {
        let ctx = Ctx::new().with_memory_limit(enclosed::workspace_bytes(3).unwrap());
        let live = ctx
            .clone()
            .with_progress(Arc::new(Cancel(ctx.clone(), stage)));
        assert_eq!(
            enclosed::run_nested(&live, 1., c, &table, &[c; 3])
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn all_probability_and_history_bits_are_worker_independent() {
    let run = || {
        let ctx = Ctx::new();
        let table = alias::build(&ctx, &[0.1, 0.7, 0.2], 64).unwrap();
        let mut bits = Vec::new();
        for width in [1, 2, 3, 8, 53, 64] {
            let c = Control::from_prepared(&uniform::prepare(&ctx, 3, 2, width).unwrap());
            let e = enclosed::run_nested(&ctx, 3.7, c, &table, &[c; 3]).unwrap();
            bits.extend(
                [
                    e.root_upper_ha(),
                    e.conditional_upper_ha(),
                    e.operator_norm_upper_ha(),
                ]
                .map(f64::to_bits),
            );
            bits.extend(e.root().failure().map(f64::to_bits));
            bits.extend(e.root().success().map(f64::to_bits));
            for b in e.branches() {
                bits.extend(b.preparation.failure().map(f64::to_bits));
                bits.extend(b.preparation.success().map(f64::to_bits));
                bits.extend(b.probability.map(f64::to_bits));
                bits.extend([b.operator_upper, b.weighted_upper_ha].map(f64::to_bits));
            }
        }
        drop(table);
        assert_eq!(ctx.memory().used(), 0);
        bits
    };
    let baseline = run();
    for n in [1, 2, 8] {
        std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..n).map(|_| scope.spawn(run)).collect();
            for job in jobs {
                assert_eq!(job.join().unwrap(), baseline);
            }
        });
    }
}
