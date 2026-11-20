//! Actual streaming comparator, tested before automatic request dispatch wiring.
#[path = "../src/interaction/family_decision.rs"]
mod family_decision;

use family_decision::{Counts, Decision, MAX_CANDIDATES, Outcome};
use qemicore_common::{QError, ctx::Ctx, schema::result::EncodingInfo, units::Energy};

fn row(kind: &str, toffolis: u64, qubits: u64, steps: u64) -> EncodingInfo {
    serde_json::from_value(serde_json::json!({
        "encoding":kind,"rank":3,"lambda":1.,"lambda_one_body":0.4,"lambda_two_body":0.6,
        "toffolis_per_step":1,"steps":steps,"toffolis":toffolis,"logical_qubits":qubits,
        "code_distance":3,"physical_qubits":100,"seconds":1.,"model":"native-row fixture"
    }))
    .unwrap()
}

fn counts(toffolis: u64, logical_qubits: u64, steps: u64) -> Counts {
    Counts {
        toffolis,
        logical_qubits,
        steps,
    }
}

#[test]
fn enclosed_eligibility_excludes_cheaper_reference_and_exhausted_rows() {
    use qemicore_common::schema::interaction_family::report::{AllocationEligibility as E, Row};
    let compact = |kind: &str, cost: u64, eligibility: E| -> Row {
        serde_json::from_value(
            serde_json::json!({"encoding":kind,"rank":3,"eigenvectors":null,
            "lambda":1.,"toffolis":cost,"logical_qubits":30,"steps":40,"toffolis_per_step":1,
            "allocation":eligibility}),
        )
        .unwrap()
    };
    let ctx = Ctx::new();
    let mut d = Decision::new(Energy::hartree(1.)).unwrap();
    let rows = [
        compact("single-factorization", 1, E::Reference),
        compact("double-factorization", 2, E::Exhausted),
        compact("tensor-hypercontraction", 100, E::Feasible),
    ];
    let (choice, replace) = d
        .consider_recorded(&ctx, Energy::hartree(0.1), &rows)
        .unwrap();
    assert!(replace);
    assert_eq!(choice.row, Some(2));
    let (fallback, replace) = d
        .consider_recorded(&ctx, Energy::hartree(0.), &rows[..2])
        .unwrap();
    assert!(!replace);
    assert_eq!(fallback.outcome, Outcome::NoCostableEncoding);
    assert!(fallback.row.is_none() && fallback.counts.is_none());
    let mut bad = rows;
    bad[0].toffolis = 0;
    let before = d.choice();
    assert!(
        d.consider_recorded(&ctx, Energy::hartree(0.), &bad)
            .is_err()
    );
    assert_eq!(d.choice(), before);
    assert_eq!(d.seen(), 2);
}

#[test]
fn enclosed_exhaustion_keeps_the_smallest_provider_bound_without_a_selected_row() {
    use qemicore_common::schema::interaction_family::report::Row;
    let row: Row = serde_json::from_value(serde_json::json!({"encoding":"single-factorization",
        "rank":3,"lambda":1.,"toffolis":1,"logical_qubits":1,"steps":1,"toffolis_per_step":1,
        "allocation":"exhausted"}))
    .unwrap();
    let ctx = Ctx::new();
    let mut d = Decision::new(Energy::hartree(0.1)).unwrap();
    for bound in [0.2, 0.01, 0.02] {
        d.consider_recorded(&ctx, Energy::hartree(bound), std::slice::from_ref(&row))
            .unwrap();
    }
    let c = d.choice().unwrap();
    assert_eq!(c.candidate, 1);
    assert!(c.row.is_none() && c.counts.is_none() && c.provider_met);
    assert_eq!(c.outcome, Outcome::NoCostableEncoding);
}

#[test]
fn recorded_rows_use_the_identical_integer_comparator_without_full_payloads() {
    use qemicore_common::schema::interaction_family::report;
    let ctx = Ctx::new();
    let mut actual = Decision::new(Energy::hartree(0.1)).unwrap();
    let mut recorded = Decision::new(Energy::hartree(0.1)).unwrap();
    for (bound, cost) in [(0.2, 8), (0.01, 9), (0.01, 8), (0.01, 8)] {
        let rows = [row("double-factorization", (1 << 60) + cost, 30, 40)];
        let compact = [report::Row {
            allocation: None,
            encoding: report::Encoding::DoubleFactorization,
            rank: rows[0].rank,
            eigenvectors: rows[0].eigenvectors,
            lambda: rows[0].lambda,
            toffolis: rows[0].toffolis,
            logical_qubits: rows[0].logical_qubits,
            steps: rows[0].steps,
            toffolis_per_step: rows[0].toffolis_per_step,
        }];
        assert_eq!(
            actual
                .consider(&ctx, Energy::hartree(bound), &rows)
                .unwrap(),
            recorded
                .consider_recorded(&ctx, Energy::hartree(bound), &compact)
                .unwrap()
        );
    }
    assert_eq!(actual.choice(), recorded.choice());
    assert_eq!(recorded.choice().unwrap().candidate, 2);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn all_rows_and_later_feasible_candidates_compete_on_actual_integer_costs() {
    let ctx = Ctx::new();
    let mut decision = Decision::new(Energy::hartree(0.1)).unwrap();
    assert_eq!(decision.seen(), 0);
    assert!(decision.choice().is_none());
    let (first, replace) = decision
        .consider(
            &ctx,
            Energy::hartree(0.09),
            &[
                row("double-factorization", 400, 30, 20),
                row("single-factorization", 300, 40, 30),
            ],
        )
        .unwrap();
    assert!(replace);
    assert_eq!(first.row, Some(1));
    assert_eq!(first.outcome, Outcome::Met);
    let (second, replace) = decision
        .consider(
            &ctx,
            Energy::hartree(0.01),
            &[
                row("tensor-hypercontraction", 200, 50, 40),
                row("single-factorization", 250, 20, 20),
            ],
        )
        .unwrap();
    assert!(replace);
    assert_eq!(second.row, Some(0));
    assert_eq!(decision.choice(), Some(second));
    let (_, replace) = decision
        .consider(
            &ctx,
            Energy::hartree(0.001),
            &[row("double-factorization", 201, 1, 1)],
        )
        .unwrap();
    assert!(!replace);
    assert_eq!(decision.seen(), 3);
    assert_eq!(decision.choice().unwrap().counts, Some(counts(200, 50, 40)));
}

#[test]
fn ties_resolve_by_qubits_steps_candidate_order_then_row_order() {
    let ctx = Ctx::new();
    let mut decision = Decision::new(Energy::hartree(1.)).unwrap();
    for (index, (qubits, steps)) in [(30, 20), (20, 30), (20, 10), (20, 10)]
        .into_iter()
        .enumerate()
    {
        let (current, replace) = decision
            .consider(
                &ctx,
                Energy::hartree(0.5),
                &[
                    row("single-factorization", 100, qubits, steps),
                    row("double-factorization", 100, qubits, steps),
                ],
            )
            .unwrap();
        assert_eq!(current.row, Some(0));
        assert_eq!(replace, index < 3);
    }
    assert_eq!(decision.choice().unwrap().candidate, 2);
}

#[test]
fn costs_above_exact_f64_integer_range_are_not_rounded_into_ties() {
    let ctx = Ctx::new();
    let mut decision = Decision::new(Energy::hartree(1.)).unwrap();
    let base = 1_u64 << 60;
    decision
        .consider(
            &ctx,
            Energy::hartree(0.2),
            &[row("single-factorization", base + 1, 10, 1)],
        )
        .unwrap();
    let (_, replace) = decision
        .consider(
            &ctx,
            Energy::hartree(0.3),
            &[row("double-factorization", base, 100, 100)],
        )
        .unwrap();
    assert!(replace);
    assert_eq!(decision.choice().unwrap().candidate, 1);
}

#[test]
fn unmet_costable_candidates_use_bounds_before_cost_but_never_beat_a_feasible_row() {
    let ctx = Ctx::new();
    let mut decision = Decision::new(Energy::hartree(0.1)).unwrap();
    decision
        .consider(
            &ctx,
            Energy::hartree(0.3),
            &[row("single-factorization", 1, 1, 1)],
        )
        .unwrap();
    let (best, replace) = decision
        .consider(
            &ctx,
            Energy::hartree(0.2),
            &[row("double-factorization", 100, 10, 10)],
        )
        .unwrap();
    assert!(replace);
    assert!(!best.provider_met);
    assert_eq!(best.outcome, Outcome::UnmetAllowance);
    let (_, replace) = decision
        .consider(
            &ctx,
            Energy::hartree(0.2),
            &[row("single-factorization", 99, 10, 10)],
        )
        .unwrap();
    assert!(replace);
    let (best, replace) = decision
        .consider(
            &ctx,
            Energy::hartree(0.1),
            &[row("tensor-hypercontraction", u64::MAX, 100, 100)],
        )
        .unwrap();
    assert!(replace);
    assert!(best.provider_met);
    assert_eq!(best.outcome, Outcome::Met);
}

#[test]
fn uncostable_is_not_zero_cost_and_provider_met_does_not_mean_cost_selection_met() {
    let ctx = Ctx::new();
    let mut decision = Decision::new(Energy::hartree(0.1)).unwrap();
    let (first, replace) = decision.consider(&ctx, Energy::hartree(0.01), &[]).unwrap();
    assert!(replace);
    assert!(first.provider_met);
    assert_eq!(first.outcome, Outcome::NoCostableEncoding);
    assert!(first.counts.is_none() && first.row.is_none());
    let (_, replace) = decision.consider(&ctx, Energy::hartree(0.), &[]).unwrap();
    assert!(replace);
    let (_, replace) = decision.consider(&ctx, Energy::hartree(-0.), &[]).unwrap();
    assert!(!replace);
    assert_eq!(decision.choice().unwrap().candidate, 1);
    let (_, replace) = decision
        .consider(
            &ctx,
            Energy::hartree(0.2),
            &[row("single-factorization", 50, 30, 20)],
        )
        .unwrap();
    assert!(replace);
    assert_eq!(decision.choice().unwrap().outcome, Outcome::UnmetAllowance);
    let (_, replace) = decision.consider(&ctx, Energy::hartree(0.), &[]).unwrap();
    assert!(!replace);
}

#[test]
fn malformed_rows_bounds_limits_and_cancellation_do_not_advance_state() {
    for target in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(Decision::new(Energy::hartree(target)).is_err());
    }
    let ctx = Ctx::new();
    let mut decision = Decision::new(Energy::hartree(1.)).unwrap();
    let good = row("single-factorization", 100, 20, 5);
    decision
        .consider(&ctx, Energy::hartree(0.2), std::slice::from_ref(&good))
        .unwrap();
    let original = decision.choice();
    for bound in [-1., f64::NAN, f64::INFINITY] {
        assert!(
            decision
                .consider(&ctx, Energy::hartree(bound), std::slice::from_ref(&good))
                .is_err()
        );
        assert_eq!(decision.choice(), original);
        assert_eq!(decision.seen(), 1);
    }
    let mut bad = good.clone();
    bad.lambda = f64::NAN;
    for rows in [
        vec![good.clone(), good.clone()],
        vec![row("unknown", 1, 1, 1)],
        vec![row("single-factorization", 0, 1, 1)],
        vec![row("single-factorization", 1, 0, 1)],
        vec![row("single-factorization", 1, 1, 0)],
        vec![bad],
        vec![good.clone(); 4],
    ] {
        assert!(
            decision
                .consider(&ctx, Energy::hartree(0.1), &rows)
                .is_err()
        );
        assert_eq!(decision.choice(), original);
        assert_eq!(decision.seen(), 1);
    }
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        decision.consider(&cancelled, Energy::hartree(0.1), &[]),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(decision.choice(), original);
    assert_eq!(decision.seen(), 1);
    for _ in 1..MAX_CANDIDATES {
        decision.consider(&ctx, Energy::hartree(0.3), &[]).unwrap();
    }
    assert!(decision.consider(&ctx, Energy::hartree(0.1), &[]).is_err());
    assert_eq!(decision.choice(), original);
    assert_eq!(decision.seen(), MAX_CANDIDATES);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn streaming_choice_matches_independent_complete_batch_enumeration() {
    let ctx = Ctx::new();
    let kinds = [
        "single-factorization",
        "double-factorization",
        "tensor-hypercontraction",
    ];
    for scenario in 0_usize..64 {
        let candidates: Vec<_> = (0..3)
            .map(|i| {
                let bound = ((scenario + 3 * i) % 7) as f64 / 3.;
                let count = (scenario / [1, 4, 16][i]) % 4;
                let rows: Vec<_> = (0..count)
                    .map(|r| {
                        row(
                            kinds[r],
                            ((17 * scenario + 7 * i + 3 * r) % 19 + 1) as u64,
                            ((i + r) % 4 + 1) as u64,
                            ((2 * i + r) % 7 + 1) as u64,
                        )
                    })
                    .collect();
                (bound, rows)
            })
            .collect();
        let mut decision = Decision::new(Energy::hartree(1.)).unwrap();
        for (bound, rows) in &candidates {
            decision
                .consider(&ctx, Energy::hartree(*bound), rows)
                .unwrap();
        }
        let mut rows: Vec<_> = candidates
            .iter()
            .enumerate()
            .flat_map(|(i, (bound, rows))| {
                rows.iter().enumerate().map(move |(j, row)| {
                    (i, j, *bound, (row.toffolis, row.logical_qubits, row.steps))
                })
            })
            .collect();
        let met = rows.iter().any(|r| r.2 <= 1.);
        if met {
            rows.retain(|r| r.2 <= 1.);
        }
        rows.sort_by(|a, b| {
            if !met {
                let bound_order = a.2.total_cmp(&b.2);
                if !bound_order.is_eq() {
                    return bound_order;
                }
            }
            (a.3, a.0, a.1).cmp(&(b.3, b.0, b.1))
        });
        let actual = decision.choice().unwrap();
        if let Some((index, row, _, cost)) = rows.first() {
            assert_eq!((actual.candidate, actual.row), (*index, Some(*row)));
            assert_eq!(actual.counts, Some(counts(cost.0, cost.1, cost.2)));
            assert_eq!(
                actual.outcome,
                if met {
                    Outcome::Met
                } else {
                    Outcome::UnmetAllowance
                }
            );
        } else {
            let expected = candidates
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.0.total_cmp(&b.1.0).then(a.0.cmp(&b.0)))
                .unwrap()
                .0;
            assert_eq!(actual.candidate, expected);
            assert_eq!(actual.outcome, Outcome::NoCostableEncoding);
            assert!(actual.row.is_none() && actual.counts.is_none());
        }
    }
}
