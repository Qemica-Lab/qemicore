//! Cutoff, k-mesh and supercell extrapolation (`materials::convergence`) on
//! synthetic convergent sequences whose limits are known in closed form.
#![allow(
    clippy::float_cmp,
    reason = "exact zero tails and spreads are compared exactly"
)]

use qemicore_common::{
    QError,
    ctx::Ctx,
    schema::error_term::{ConfidenceBasis, TermKind},
};
use qemicore_resource::materials::convergence::{self, Axis, Form, MAX_RUNS, Run};

fn runs(parameters: &[f64], energy: impl Fn(f64) -> f64) -> Vec<Run> {
    parameters
        .iter()
        .map(|&parameter| Run {
            parameter,
            energy: energy(parameter),
        })
        .collect()
}

#[test]
fn a_geometric_sequence_is_summed_exactly() {
    let ctx = Ctx::new();
    // E(x) = −10 + 0.3 · 0.5^(x/2) on cutoffs 10, 12, 14 Ha: ratio 0.5.
    let limit = -10.0;
    let energy = |x: f64| limit + 0.3 * 0.5_f64.powf(x / 2.0);
    let three = runs(&[10.0, 12.0, 14.0], energy);
    let out = convergence::run(&ctx, Axis::Cutoff, Form::Geometric, &three).unwrap();
    assert!((out.limit - limit).abs() < 1e-14, "{out:?}");
    assert!((out.ratio.unwrap() - 0.5).abs() < 1e-12);
    assert!((out.tail - (limit - energy(14.0))).abs() < 1e-14);
    // The limit is below the last run: the interval extends downward only,
    // and with no spare run there is no spread.
    assert_eq!(out.term.kind, TermKind::PlaneWaveCutoff);
    assert_eq!(out.term.basis, ConfidenceBasis::Heuristic);
    assert!((out.term.minus - out.tail.abs()).abs() < 1e-15);
    assert_eq!(out.term.plus, 0.0);
    assert!(out.previous_limit.is_none());
    assert!(
        out.term
            .source
            .as_deref()
            .unwrap()
            .contains("no internal check")
    );

    // A fourth run: the earlier window extrapolates to the same limit.
    let four = runs(&[8.0, 10.0, 12.0, 14.0], energy);
    let out = convergence::run(&ctx, Axis::KMesh, Form::Geometric, &four).unwrap();
    assert_eq!(out.term.kind, TermKind::KPoint);
    assert!((out.previous_limit.unwrap() - limit).abs() < 1e-13);
    assert!(out.term.plus < 1e-13);

    // An exactly converged sequence has no tail.
    let flat = runs(&[1.0, 2.0, 3.0], |_| -4.0);
    let out = convergence::run(&ctx, Axis::KMesh, Form::Geometric, &flat).unwrap();
    assert_eq!(out.tail, 0.0);
    assert_eq!((out.term.minus, out.term.plus), (0.0, 0.0));
}

#[test]
fn a_power_law_has_its_exponent_and_limit_recovered() {
    let ctx = Ctx::new();
    for (p, amplitude) in [(1.5, 2.0), (3.0, -0.7), (0.5, 0.01)] {
        let limit = -5.0;
        let energy = |x: f64| limit + amplitude * x.powf(-p);
        let seq = runs(&[4.0, 6.0, 9.0], energy);
        let out = convergence::run(&ctx, Axis::Cutoff, Form::PowerLaw, &seq).unwrap();
        assert!((out.exponent.unwrap() - p).abs() < 1e-9, "{out:?}");
        assert!((out.limit - limit).abs() < 1e-11, "{out:?}");
        // The interval is on the side of the limit.
        if amplitude > 0.0 {
            assert!(out.term.minus > 0.0 && out.term.plus == 0.0);
        } else {
            assert!(out.term.plus > 0.0 && out.term.minus == 0.0);
        }
    }
}

#[test]
fn makov_payne_supercell_extrapolation_is_exact_for_its_own_form_and_reports_the_next_order() {
    let ctx = Ctx::new();
    // A charged cell: E(L) = E∞ + q/L exactly. Richardson with p = 1 from two
    // edge lengths is exact.
    let limit = -42.0;
    let pure = runs(&[10.0, 15.0], |l| limit + 0.8 / l);
    let out = convergence::run(&ctx, Axis::Supercell, Form::FixedPower(1.0), &pure).unwrap();
    assert_eq!(out.term.kind, TermKind::Supercell);
    assert!((out.limit - limit).abs() < 1e-13);
    // An L⁻³ term the form does not have biases the two-run limit; a third
    // run exposes it as the spread between the two windows.
    let energy = |l: f64| limit + 0.8 / l + 30.0 / l.powi(3);
    let seq = runs(&[10.0, 15.0, 20.0], energy);
    let out = convergence::run(&ctx, Axis::Supercell, Form::FixedPower(1.0), &seq).unwrap();
    // The two-run limit is Richardson's formula on the last two runs,
    // evaluated here directly.
    let (l1, l2) = (15.0_f64, 20.0_f64);
    let biased = (l2 * energy(l2) - l1 * energy(l1)) / (l2 - l1);
    assert!((out.limit - biased).abs() < 1e-13);
    let earlier = (l1 * energy(l1) - 10.0 * energy(10.0)) / (l1 - 10.0);
    assert!((out.previous_limit.unwrap() - earlier).abs() < 1e-13);
    let spread = (earlier - biased).abs();
    assert!(spread > 0.0);
    assert!((out.term.plus - (out.tail.max(0.0) + spread)).abs() < 1e-15);
    // A neutral cell's pure L⁻³ sequence is exact under p = 3.
    let neutral = runs(&[10.0, 15.0], |l| limit + 30.0 / l.powi(3));
    let out = convergence::run(&ctx, Axis::Supercell, Form::FixedPower(3.0), &neutral).unwrap();
    assert!((out.limit - limit).abs() < 1e-13);
}

#[test]
fn sequences_outside_the_assumed_form_are_refused() {
    let ctx = Ctx::new();
    let unsupported = |r: qemicore_common::Result<convergence::Extrapolation>| {
        assert!(matches!(r, Err(QError::Unsupported { .. })), "{r:?}");
    };
    // A smeared metal's k-mesh sequence oscillates.
    let oscillating = runs(&[4.0, 6.0, 8.0], |n| {
        -3.0 + 0.01 * (-1.0_f64).powf(n / 2.0) / n
    });
    unsupported(convergence::run(
        &ctx,
        Axis::KMesh,
        Form::Geometric,
        &oscillating,
    ));
    unsupported(convergence::run(
        &ctx,
        Axis::KMesh,
        Form::PowerLaw,
        &oscillating,
    ));
    // Growing steps.
    let growing = runs(&[1.0, 2.0, 3.0], |x| x * x);
    unsupported(convergence::run(
        &ctx,
        Axis::Cutoff,
        Form::Geometric,
        &growing,
    ));
    unsupported(convergence::run(
        &ctx,
        Axis::Cutoff,
        Form::PowerLaw,
        &growing,
    ));
    // A zero step gives a power law nothing to fit.
    let stalled = runs(&[1.0, 2.0, 3.0], |x| if x < 2.5 { -1.0 } else { -1.1 });
    unsupported(convergence::run(
        &ctx,
        Axis::Cutoff,
        Form::PowerLaw,
        &stalled,
    ));
}

#[test]
fn malformed_sequences_are_refused_and_the_run_is_cancellable() {
    let ctx = Ctx::new();
    let invalid = |r: qemicore_common::Result<convergence::Extrapolation>| {
        assert!(matches!(r, Err(QError::InvalidInput { .. })), "{r:?}");
    };
    let good = runs(&[10.0, 12.0, 14.0], |x| -1.0 + (-x).exp());
    invalid(convergence::run(
        &ctx,
        Axis::Cutoff,
        Form::Geometric,
        &good[..2],
    ));
    invalid(convergence::run(
        &ctx,
        Axis::Cutoff,
        Form::FixedPower(1.0),
        &good[..1],
    ));
    let many: Vec<Run> = (1..=MAX_RUNS + 1)
        .map(|i| Run {
            parameter: i as f64,
            energy: -1.0 / i as f64,
        })
        .collect();
    invalid(convergence::run(&ctx, Axis::Cutoff, Form::PowerLaw, &many));
    let uneven = runs(&[10.0, 12.0, 15.0], |x| -1.0 + (-x).exp());
    invalid(convergence::run(
        &ctx,
        Axis::Cutoff,
        Form::Geometric,
        &uneven,
    ));
    let decreasing = runs(&[14.0, 12.0, 10.0], |x| -1.0 + (-x).exp());
    invalid(convergence::run(
        &ctx,
        Axis::Cutoff,
        Form::PowerLaw,
        &decreasing,
    ));
    let mut nan = good.clone();
    nan[1].energy = f64::NAN;
    invalid(convergence::run(&ctx, Axis::Cutoff, Form::PowerLaw, &nan));
    let mut zero = good.clone();
    zero[0].parameter = 0.0;
    invalid(convergence::run(&ctx, Axis::Cutoff, Form::PowerLaw, &zero));
    for p in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        invalid(convergence::run(
            &ctx,
            Axis::Supercell,
            Form::FixedPower(p),
            &good,
        ));
    }
    ctx.cancel_token().cancel();
    assert!(matches!(
        convergence::run(&ctx, Axis::Cutoff, Form::Geometric, &good),
        Err(QError::Cancelled { .. })
    ));
}

#[test]
fn each_axis_has_its_budget_kind() {
    assert_eq!(Axis::Cutoff.kind(), TermKind::PlaneWaveCutoff);
    assert_eq!(Axis::KMesh.kind(), TermKind::KPoint);
    assert_eq!(Axis::Supercell.kind(), TermKind::Supercell);
}
