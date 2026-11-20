//! Magic-state cultivation against Gidney, Shutty and Jones (2024).
//!
//! Source: C. Gidney, N. Shutty and C. Jones, "Magic state cultivation:
//! growing T states as cheap as CNOT gates", arXiv:2409.17595v1, read in its
//! LaTeX source. Every expected value is printed in the paper's text or in
//! its comparison table (Figure 2, `fig:historical-comparison`); nothing is
//! read off a plot or from the data the plots were drawn from.
//!
//! | quantity | printed where | status |
//! |---|---|---|
//! | error and discard rates, four rows, ungrown and end to end | Figure 2 table | transcribed; held here entry by entry |
//! | end-to-end error 2e-9 at p = 1e-3 and 4e-11 at p = 5e-4 | abstract and conclusion | reproduced |
//! | "50x logical error rate improvement" from halving p | conclusion | reproduced (2e-9 / 4e-11) |
//! | 100 attempts per kept state, d1 = 5, p = 1e-3; 10 at p = 5e-4 | Results, Simulations | reproduced from the discard rates |
//! | 4 attempts per kept state, d1 = 3, p = 1e-3 | Results, Simulations | **not reproduced**: the table's 80% discard gives 5; the text's figure belongs to another gap cutoff on a plotted curve |
//! | d1 = 5 "beats d1 = 3 by three orders of magnitude" at p = 1e-3 | Results, Simulations | reproduced (3e-6 / 2e-9 = 1500) |
//! | expected qubit·rounds, footprint, rounds per attempt | Figure 1, `fig:cultivation-lifetime` (plots) | refused by name |
//! | the "10x cost reduction" from halving p | conclusion | not compared: a volume, which is plotted only |

use qemicore_common::{QError, ctx::Ctx};
use qemicore_resource::Device;
use qemicore_resource::factory::FactoryModelId;
use qemicore_resource::factory::cultivation::{
    Estimate, FINAL_DISTANCE, REFUSED, Resources, Settings, TABLE, estimate,
};

fn device(error_rate: f64) -> Device {
    Device {
        error_rate,
        cycle_seconds: 1e-6,
    }
}

fn resources(out: Estimate) -> Resources {
    match out {
        Estimate::Estimated { resources, model } => {
            assert!(model.contains("arXiv:2409.17595"), "{model}");
            resources
        }
        Estimate::Unavailable { reason, .. } => panic!("unavailable: {reason}"),
    }
}

/// The four "(This Paper)" rows, column by column as printed.
#[test]
fn the_table_rows_are_the_printed_ones() {
    let printed = [
        (1e-3, 3, "6e-7", "35%", Some(("3e-6", "80%"))),
        (1e-3, 5, "6e-10", "85%", Some(("2e-9", "99%"))),
        (5e-4, 5, "2e-11", "65%", Some(("4e-11", "90%"))),
        (1e-4, 5, "6e-15", "20%", None),
    ];
    let percent = |x: f64| format!("{:.0}%", 100.0 * x);
    for (row, (noise, d1, error, discard, end)) in TABLE.iter().zip(printed) {
        assert_eq!(row.noise.to_bits(), f64::to_bits(noise));
        assert_eq!(row.fault_distance, d1);
        assert_eq!(format!("{:.0e}", row.ungrown_error), error);
        assert_eq!(percent(row.ungrown_discard), discard);
        let got = row
            .end_to_end_error
            .zip(row.end_to_end_discard)
            .map(|(e, d)| (format!("{e:.0e}"), percent(d)));
        assert_eq!(
            got,
            end.map(|(e, d)| (e.to_owned(), d.to_owned())),
            "{row:?}"
        );
    }
    assert_eq!(FINAL_DISTANCE, 15);
}

/// Abstract and conclusion: 2e-9 at 1e-3, 4e-11 at 5e-4, a 50x improvement;
/// Results: 100 and 10 attempts per kept state for d1 = 5.
#[test]
fn the_figures_quoted_in_the_text_follow_from_the_table() {
    let ctx = Ctx::new();
    // One state at a target only d1 = 5 meets.
    let tight = Settings {
        target_failure: 1e-8,
        fault_distance: None,
    };
    let at_1e3 = resources(estimate(&ctx, device(1e-3), 1, tight).unwrap());
    let at_5e4 = resources(estimate(&ctx, device(1e-3 / 2.0), 1, tight).unwrap());
    assert_eq!(at_1e3.row.fault_distance, 5);
    assert_eq!(format!("{:.0e}", at_1e3.t_state_error), "2e-9");
    assert_eq!(format!("{:.0e}", at_5e4.t_state_error), "4e-11");
    assert_eq!(
        format!("{:.0}", at_1e3.t_state_error / at_5e4.t_state_error),
        "50"
    );
    assert_eq!(format!("{:.0}", at_1e3.attempts_per_state), "100");
    assert_eq!(format!("{:.0}", at_5e4.attempts_per_state), "10");
    // "three orders of magnitude" better than d1 = 3 at p = 1e-3.
    let d3 = resources(
        estimate(
            &ctx,
            device(1e-3),
            1,
            Settings {
                target_failure: 0.5,
                fault_distance: Some(3),
            },
        )
        .unwrap(),
    );
    let ratio = d3.t_state_error / at_1e3.t_state_error;
    assert!((1e3..1e4).contains(&ratio), "{ratio}");
    // The text's "4 attempts per kept shot" for d1 = 3 is not the table's 80%.
    assert_eq!(format!("{:.0}", d3.attempts_per_state), "5");
}

/// The smallest fault distance that meets the target is chosen, and the
/// failure is `N_T · ε`.
#[test]
fn the_smallest_sufficient_fault_distance_is_chosen() {
    let ctx = Ctx::new();
    let loose = Settings::default();
    // 1000 states at 3e-6 each: 3e-3 within 1e-2, so d1 = 3.
    let small = resources(estimate(&ctx, device(1e-3), 1000, loose).unwrap());
    assert_eq!(small.row.fault_distance, 3);
    assert_eq!(
        small.magic_state_failure.to_bits(),
        (1000.0 * 3e-6_f64).to_bits()
    );
    assert_eq!(
        small.expected_attempts.to_bits(),
        (1000.0 / (1.0 - 0.80_f64)).to_bits()
    );
    // 1e6 states: 3 at d1 = 3, 2e-3 at d1 = 5.
    let large = resources(estimate(&ctx, device(1e-3), 1_000_000, loose).unwrap());
    assert_eq!(large.row.fault_distance, 5);
    // 1e8 states miss even d1 = 5 (0.2).
    match estimate(&ctx, device(1e-3), 100_000_000, loose).unwrap() {
        Estimate::Unavailable { reason, model } => {
            assert!(reason.contains("no printed cultivation row"), "{reason}");
            assert!(model.contains("REFUSED"), "{model}");
        }
        other @ Estimate::Estimated { .. } => panic!("{other:?}"),
    }
}

/// Untabulated noise is refused, not interpolated; the model names every
/// refused quantity.
#[test]
fn untabulated_points_and_plotted_quantities_are_refused_by_name() {
    let ctx = Ctx::new();
    for p in [2e-3, 7e-4, 1e-4] {
        match estimate(&ctx, device(p), 10, Settings::default()) {
            Err(QError::Unsupported { hint, .. }) => {
                assert!(hint.unwrap().contains("every other point is a plot"));
            }
            other => panic!("p = {p}: {other:?}"),
        }
    }
    let forced = Settings {
        fault_distance: Some(7),
        ..Settings::default()
    };
    assert!(matches!(
        estimate(&ctx, device(1e-3), 10, forced),
        Err(QError::Unsupported { .. })
    ));
    assert!(estimate(&ctx, device(f64::NAN), 1, Settings::default()).is_err());
    let bad_target = Settings {
        target_failure: 1.0,
        ..Settings::default()
    };
    assert!(estimate(&ctx, device(1e-3), 1, bad_target).is_err());
    let Estimate::Estimated { model, .. } =
        estimate(&ctx, device(1e-3), 1, Settings::default()).unwrap()
    else {
        panic!("estimated");
    };
    for refused in REFUSED {
        assert!(model.contains(refused), "{refused}");
    }
    assert!(model.contains("qubit-rounds"));
    assert!(model.contains("No physical qubits or time"));
    // The selector a job field names.
    assert_eq!(FactoryModelId::default(), FactoryModelId::FifteenToOne);
    assert_eq!(
        serde_json::to_string(&FactoryModelId::Cultivation).unwrap(),
        "\"cultivation\""
    );
}
