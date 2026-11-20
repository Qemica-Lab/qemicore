//! Interval propagation against closed forms.
//!
//! Every expected number here is computed in the test from SI constants or by
//! hand, never read back from the code under test.
#![allow(clippy::float_cmp)]

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Combination, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::units::{BOLTZMANN_HARTREE_PER_KELVIN, Energy};
use qemicore_uq::propagate::{Propagated, Quantity, Remainder, Route, delta, linear, monotone};

/// The molar gas constant, `k_B N_A`, both exact in the 2019 SI.
const R_SI: f64 = 1.380_649e-23 * 6.022_140_76e23;
/// The thermochemical calorie, exact by definition.
const JOULES_PER_KCAL: f64 = 4184.0;

fn term(kind: TermKind, minus: f64, plus: f64, basis: ConfidenceBasis) -> ErrorTerm {
    ErrorTerm::asymmetric(kind, minus, plus, basis)
}

fn symmetric(magnitude: f64) -> ErrorTerm {
    ErrorTerm::symmetric(TermKind::Method, magnitude, ConfidenceBasis::Calibrated)
}

fn barrier(ctx: &Ctx, kcal: f64, uncertainty_kcal: f64) -> Propagated {
    let q = Quantity::with_terms(
        "barrier",
        Energy::kcal_per_mol(kcal).as_hartree(),
        [(
            "method",
            symmetric(Energy::kcal_per_mol(uncertainty_kcal).as_hartree()),
        )],
    );
    linear::run(ctx, "barrier", &[(1.0, &q)], 0.0, Combination::Linear).unwrap()
}

/// "±1 kcal/mol at 298 K is a factor of 5.4 on a rate, ±2 a factor
/// of 29". The exact factors are `exp(δ/RT)`, here from SI constants.
#[test]
fn one_and_two_kcal_per_mol_are_factors_of_5_4_and_29() {
    let ctx = Ctx::new();
    for (temperature, one, two) in [(298.15, 5.408, 29.24), (298.0, 5.412, 29.29)] {
        for (delta_kcal, quoted, rounded) in [(1.0, one, 5.4), (2.0, two, 29.0)] {
            let expected = (delta_kcal * JOULES_PER_KCAL / (R_SI * temperature)).exp();
            assert!((expected - quoted).abs() < 5e-3, "{expected} vs {quoted}");
            let rate = monotone::boltzmann(
                &ctx,
                "rate",
                &barrier(&ctx, 15.0, delta_kcal),
                BOLTZMANN_HARTREE_PER_KELVIN * temperature,
                1.0e13,
            )
            .unwrap();
            // Symmetric in the energy, so the same factor both ways — and
            // therefore asymmetric about the rate itself.
            assert!((rate.factor_up() / expected - 1.0).abs() < 1e-8);
            assert!((rate.factor_down() / expected - 1.0).abs() < 1e-8);
            assert!(rate.plus > 3.0 * rate.minus);
            let shown = if delta_kcal == 1.0 {
                (rate.factor_up() * 10.0).round() / 10.0
            } else {
                rate.factor_up().round()
            };
            assert_eq!(shown, rounded);
            assert_eq!(rate.route, Route::MonotoneEndpoints);
        }
    }
}

#[test]
fn each_combination_rule_gives_its_closed_form() {
    let ctx = Ctx::new();
    let a = Quantity::with_terms(
        "a",
        1.0,
        [(
            "a",
            term(TermKind::Method, 0.3, 0.1, ConfidenceBasis::Bound),
        )],
    );
    let b = Quantity::with_terms(
        "b",
        2.0,
        [(
            "b",
            term(TermKind::Basis, 0.0, 0.25, ConfidenceBasis::Bound),
        )],
    );
    let c = Quantity::with_terms("c", 3.0, [("c", symmetric(0.5))]);
    let terms = [(2.0, &a), (-3.0, &b), (1.0, &c)];
    // Per identity on y = 2a − 3b + c: a → (0.6, 0.2); b → (0.75, 0.0) with its
    // sides exchanged by the negative coefficient; c → (0.5, 0.5).
    let expect = |combination, minus: f64, plus: f64| {
        let y = linear::run(&ctx, "y", &terms, 10.0, combination).unwrap();
        assert!((y.value - 9.0).abs() < 1e-15);
        assert!(
            (y.minus - minus).abs() < 1e-15,
            "{combination:?} {}",
            y.minus
        );
        assert!((y.plus - plus).abs() < 1e-15, "{combination:?} {}", y.plus);
        y
    };
    expect(Combination::Linear, 1.85, 0.7);
    expect(
        Combination::Quadrature,
        (0.36_f64 + 0.5625 + 0.25).sqrt(),
        (0.04_f64 + 0.25).sqrt(),
    );
    let worst = expect(Combination::WorstCase, 0.75, 0.5);
    // Worst-case gives a side to its largest term: `b` below and `c` above,
    // weighted by the side widths 0.75 and 0.5.
    let fraction = |id: &str| {
        worst
            .contributions
            .iter()
            .find(|k| k.source.id == id)
            .unwrap()
            .fraction
    };
    assert!((fraction("b") - 0.75 / 1.25).abs() < 1e-15);
    assert!((fraction("c") - 0.5 / 1.25).abs() < 1e-15);
    assert_eq!(fraction("a"), 0.0);
}

#[test]
fn fractions_sum_to_one_and_name_the_term_to_improve() {
    let ctx = Ctx::new();
    let x = Quantity::with_terms(
        "x",
        0.0,
        [
            (
                "basis",
                term(TermKind::Basis, 0.0, 0.4, ConfidenceBasis::Calibrated),
            ),
            (
                "method",
                term(TermKind::Method, 1.5, 1.0, ConfidenceBasis::Calibrated),
            ),
            (
                "grid",
                term(TermKind::Numeric, 0.01, 0.01, ConfidenceBasis::Bound),
            ),
        ],
    );
    for combination in [
        Combination::Linear,
        Combination::Quadrature,
        Combination::WorstCase,
    ] {
        let y = linear::run(&ctx, "y", &[(1.0, &x)], 0.0, combination).unwrap();
        let total: f64 = y.contributions.iter().map(|c| c.fraction).sum();
        assert!((total - 1.0).abs() < 1e-15, "{combination:?}: {total}");
        assert_eq!(y.dominant().unwrap().source.id, "method");
        assert!(
            y.contributions
                .windows(2)
                .all(|w| w[0].fraction >= w[1].fraction)
        );
        // The same holds after a nonlinear map.
        let mapped = monotone::boltzmann(&ctx, "k", &y, 0.7, 2.0).unwrap();
        let total: f64 = mapped.contributions.iter().map(|c| c.fraction).sum();
        assert!((total - 1.0).abs() < 1e-15);
        assert_eq!(mapped.dominant().unwrap().source.id, "method");
    }
    // Linear rule by hand: widths 0.4, 2.5 and 0.02 of 2.92.
    let y = linear::run(&ctx, "y", &[(1.0, &x)], 0.0, Combination::Linear).unwrap();
    assert!((y.contributions[0].fraction - 2.5 / 2.92).abs() < 1e-15);
    assert!((y.contributions[1].fraction - 0.4 / 2.92).abs() < 1e-15);
}

/// A → B → C → A sums to nothing, value and interval, when each species
/// carries its own error under its own identity.
#[test]
fn a_thermodynamic_cycle_closes_with_its_shared_terms_cancelled() {
    let ctx = Ctx::new();
    let species = |label: &str, energy: f64, own: f64| {
        Quantity::with_terms(
            label,
            energy,
            [
                (format!("species:{label}"), symmetric(own)),
                ("method".to_owned(), symmetric(0.004)),
            ],
        )
    };
    let (a, b, c) = (
        species("A", -76.412, 0.001),
        species("B", -76.398, 0.002),
        species("C", -76.431, 0.0005),
    );
    let step = |label: &str, from: &Quantity, to: &Quantity| {
        linear::run(
            &ctx,
            label,
            &[(1.0, to), (-1.0, from)],
            0.0,
            Combination::Linear,
        )
        .unwrap()
    };
    let (ab, bc, ca) = (
        step("A→B", &a, &b),
        step("B→C", &b, &c),
        step("C→A", &c, &a),
    );
    // One step keeps its species terms and loses the shared method term.
    assert!((ab.plus - 0.003).abs() < 1e-18);
    assert!(
        ab.contributions
            .iter()
            .any(|k| k.source.id == "method" && k.fraction == 0.0)
    );

    let legs = [
        ab.as_quantity().unwrap(),
        bc.as_quantity().unwrap(),
        ca.as_quantity().unwrap(),
    ];
    let cycle = linear::run(
        &ctx,
        "cycle",
        &[(1.0, &legs[0]), (1.0, &legs[1]), (1.0, &legs[2])],
        0.0,
        Combination::Linear,
    )
    .unwrap();
    assert!(cycle.value.abs() < 1e-13);
    assert_eq!((cycle.minus, cycle.plus), (0.0, 0.0));
    assert!(cycle.contributions.iter().all(|k| k.source.plus() == 0.0));

    // Without the species identities the same cycle would report 2×(sum).
    let anonymous = |q: &Quantity, tag: &str| {
        let mut q = q.clone();
        for source in &mut q.sources {
            source.id = format!("{tag}:{}", source.id);
        }
        q
    };
    let unshared = linear::run(
        &ctx,
        "cycle",
        &[
            (1.0, &anonymous(&legs[0], "1")),
            (1.0, &anonymous(&legs[1], "2")),
            (1.0, &anonymous(&legs[2], "3")),
        ],
        0.0,
        Combination::Linear,
    )
    .unwrap();
    assert!((unshared.plus - 2.0 * (0.001 + 0.002 + 0.0005)).abs() < 1e-17);
}

#[test]
fn the_weakest_basis_travels_through_every_route() {
    use ConfidenceBasis::{Bound, Calibrated, Heuristic};
    let ctx = Ctx::new();
    let quantity = |bases: &[ConfidenceBasis]| {
        Quantity::with_terms(
            "x",
            1.0,
            bases
                .iter()
                .enumerate()
                .map(|(at, basis)| (format!("t{at}"), term(TermKind::Numeric, 0.1, 0.1, *basis))),
        )
    };
    for (bases, weakest) in [
        (vec![Bound, Bound], Some(Bound)),
        (vec![Bound, Calibrated], Some(Calibrated)),
        (vec![Calibrated, Heuristic, Bound], Some(Heuristic)),
        (vec![], None),
    ] {
        let x = quantity(&bases);
        let y = linear::run(&ctx, "y", &[(1.0, &x)], 0.0, Combination::Linear).unwrap();
        assert_eq!(y.basis, weakest);
        let k = monotone::boltzmann(&ctx, "k", &y, 1.0, 1.0).unwrap();
        assert_eq!(k.basis, weakest);
        let f = |p: &[f64]| p[0] * p[0];
        let relation = delta::Relation {
            function: &f,
            gradient: None,
            curvature_bound: None,
        };
        let d = delta::run(&ctx, "d", &[&x], &relation, Combination::Linear).unwrap();
        assert_eq!(d.basis, weakest);
    }
}

/// On a monotone relation both routes apply, and the first-order interval may
/// differ from the exact one by no more than the remainder it reports.
#[test]
fn the_first_order_interval_misses_the_exact_one_by_at_most_its_remainder() {
    let ctx = Ctx::new();
    let x = Quantity::with_terms("x", 1.0, [("m", symmetric(0.3))]);
    let exact = monotone::boltzmann(
        &ctx,
        "exp(-x)",
        &linear::run(&ctx, "x", &[(1.0, &x)], 0.0, Combination::Linear).unwrap(),
        1.0,
        1.0,
    )
    .unwrap();
    let f = |p: &[f64]| (-p[0]).exp();
    // |f''| = exp(−x) ≤ exp(−0.7) on the box.
    let bound = (-0.7_f64).exp();
    for curvature_bound in [Some(bound), None] {
        let relation = delta::Relation {
            function: &f,
            gradient: None,
            curvature_bound,
        };
        let first = delta::run(&ctx, "exp(-x)", &[&x], &relation, Combination::Linear).unwrap();
        assert_eq!(first.route, Route::FirstOrder);
        // First order is symmetric: 0.3·exp(−1) both ways.
        assert!((first.plus - 0.3 * (-1.0_f64).exp()).abs() < 1e-9);
        assert!((first.minus - first.plus).abs() < 1e-18);
        let remainder = match first.first_order.unwrap().remainder {
            Remainder::Bounded(r) => {
                assert!(curvature_bound.is_some());
                assert!((r - 0.5 * bound * 0.09).abs() < 1e-16);
                r
            }
            Remainder::Estimated(r) => {
                assert!(curvature_bound.is_none());
                r
            }
        };
        assert!(remainder > 0.0);
        if curvature_bound.is_some() {
            assert!((exact.plus - first.plus).abs() <= remainder);
            assert!((exact.minus - first.minus).abs() <= remainder);
        } else {
            // The estimate is the mean of the two exact second-order misses.
            let mean = 0.5 * ((exact.plus - first.plus) + (first.minus - exact.minus));
            assert!((remainder - mean).abs() < 1e-9);
        }
    }
}

#[test]
fn the_result_is_a_pure_function_of_its_inputs() {
    let ctx = Ctx::new();
    let build = || {
        let a = Quantity::with_terms(
            "a",
            0.031,
            [("m", symmetric(0.002)), ("a", symmetric(0.001))],
        );
        let b = Quantity::with_terms(
            "b",
            0.012,
            [("m", symmetric(0.002)), ("b", symmetric(0.001))],
        );
        let gap = linear::run(
            &ctx,
            "gap",
            &[(1.0, &a), (-1.0, &b)],
            0.0,
            Combination::Quadrature,
        )
        .unwrap();
        monotone::boltzmann(&ctx, "k", &gap, 9.4e-4, 6.2e12).unwrap()
    };
    let (first, second) = (build(), build());
    assert_eq!(format!("{first:?}"), format!("{second:?}"));
    assert_eq!(first.value.to_bits(), second.value.to_bits());
    assert_eq!(first.plus.to_bits(), second.plus.to_bits());
    // Equal fractions keep declaration order.
    assert_eq!(first.contributions[0].source.id, "a");
    assert_eq!(first.contributions[1].source.id, "b");
    assert_eq!(first.contributions[2].source.id, "m");
}
