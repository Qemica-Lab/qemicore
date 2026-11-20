//! The seeded bootstrap against what it must reproduce where the answer
//! is known: the central-limit standard error of a linear estimate, the
//! nominal coverage of its intervals over repeated experiments, and
//! bitwise independence of the thread count. The data are shots of the
//! grouped Pauli estimator on minimal-basis H2 (4 qubits).
#![allow(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "bitwise comparisons, small test counts and tests that list their cases"
)]

mod support;

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_corr::casci::Sector;
use qemicore_estim::bootstrap::{self, Interval, Options};
use qemicore_estim::grouping::{self, Commutation};
use qemicore_estim::pauli_estimation::{self as pe, Plan};
use qemicore_estim::purification;
use qemicore_estim::rdm::{self, ObservableSet, Request};
use qemicore_estim::{Confidence, Observable};

type Histograms = Vec<Vec<(usize, u64)>>;

fn energy_plan(ctx: &Ctx, h2: &support::H2, commutation: Commutation) -> Plan {
    let observable = Observable::from_pauli_sum(&h2.hamiltonian).unwrap();
    pe::plan(ctx, &[observable], &grouping::Options { commutation }).unwrap()
}

fn energy(plan: &Plan, histograms: &[Vec<(usize, u64)>]) -> qemicore_common::Result<Vec<f64>> {
    Ok(vec![
        pe::read_histograms(plan, histograms)?.estimates[0].value,
    ])
}

fn bits(interval: &Interval) -> [u64; 8] {
    [
        interval.value,
        interval.mean,
        interval.standard_error,
        interval.bias,
        interval.lower,
        interval.upper,
        interval.basic_lower,
        interval.basic_upper,
    ]
    .map(f64::to_bits)
}

/// The counts of the estimator read back are the estimator: the estimate,
/// its error bar, the shots and the per-string estimates, to the bit.
#[test]
fn histograms_read_back_are_the_estimate_to_the_bit() {
    let ctx = Ctx::new();
    let h2 = support::h2(&ctx);
    for commutation in [Commutation::QubitWise, Commutation::General] {
        let plan = energy_plan(&ctx, &h2, commutation);
        for allocation in [pe::Allocation::WeightProportional, pe::Allocation::Uniform] {
            let options = pe::Options {
                seed: Some(41),
                allocation,
                ..pe::Options::new(1_500)
            };
            let direct = pe::estimate(&ctx, &h2.state, &plan, &options).unwrap();
            let histograms = pe::sample_histograms(&ctx, &h2.state, &plan, &options).unwrap();
            let read = pe::read_histograms(&plan, &histograms).unwrap();
            assert_eq!(direct, read);
            assert_eq!(
                direct.estimates[0].value.to_bits(),
                read.estimates[0].value.to_bits()
            );
            assert_eq!(
                histograms
                    .iter()
                    .map(|h| h.iter().map(|&(_, c)| c).sum::<u64>())
                    .collect::<Vec<_>>(),
                direct.shots.iter().map(|&n| n as u64).collect::<Vec<_>>()
            );
        }
    }
}

#[test]
fn malformed_histograms_are_refused() {
    let ctx = Ctx::new();
    let h2 = support::h2(&ctx);
    let plan = energy_plan(&ctx, &h2, Commutation::QubitWise);
    let options = pe::Options {
        seed: Some(2),
        ..pe::Options::new(500)
    };
    let good = pe::sample_histograms(&ctx, &h2.state, &plan, &options).unwrap();
    let refused = |histograms: &Histograms| {
        matches!(
            pe::read_histograms(&plan, histograms),
            Err(QError::InvalidInput { .. })
        )
    };
    assert!(refused(&good[1..].to_vec()));
    let mut unordered = good.clone();
    unordered[0] = vec![(3, 5), (1, 5)];
    assert!(refused(&unordered));
    let mut repeated = good.clone();
    repeated[0] = vec![(1, 5), (1, 5)];
    assert!(refused(&repeated));
    let mut outside = good.clone();
    outside[0] = vec![(1, 5), (16, 5)];
    assert!(refused(&outside));
    let mut starved = good;
    starved[0] = vec![(1, 1)];
    assert!(refused(&starved));
}

/// For a statistic that is linear in the counts the bootstrap must
/// reproduce the central-limit standard error and report no bias.
#[test]
fn the_bootstrap_error_of_a_linear_estimate_is_its_standard_error() {
    let ctx = Ctx::new();
    let h2 = support::h2(&ctx);
    let plan = energy_plan(&ctx, &h2, Commutation::QubitWise);
    let options = pe::Options {
        seed: Some(7),
        ..pe::Options::new(4_000)
    };
    let histograms = pe::sample_histograms(&ctx, &h2.state, &plan, &options).unwrap();
    let direct = pe::read_histograms(&plan, &histograms).unwrap().estimates[0];
    let out = bootstrap::run(
        &ctx,
        &histograms,
        &Options {
            replicas: 800,
            seed: Some(3),
            level: 0.95,
        },
        |strata| energy(&plan, strata),
    )
    .unwrap();
    assert_eq!(out.basis, Confidence::Estimate);
    assert_eq!((out.replicas, out.intervals.len()), (800, 1));
    let interval = out.intervals[0];
    assert_eq!(interval.value.to_bits(), direct.value.to_bits());
    // The standard deviation of 800 replicas is known to about
    // 1/√1600 = 2.5 %; 10 % is four of those.
    let ratio = interval.standard_error / direct.standard_error;
    assert!((ratio - 1.0).abs() < 0.10, "{ratio}");
    // The mean of 800 replicas is known to σ/√800; five of those.
    assert!(
        interval.bias.abs() < 5.0 * interval.standard_error / 800.0_f64.sqrt(),
        "{interval:?}"
    );
    // A 95 % percentile interval of a near-normal estimate is ±1.96 σ.
    let half = 0.5 * (interval.upper - interval.lower) / interval.standard_error;
    assert!((half - 1.96).abs() < 0.25, "{half}");
    assert!(interval.lower < interval.value && interval.value < interval.upper);
}

/// Over repeated experiments the 90 % interval holds the exact energy
/// about nine times in ten.
#[test]
fn intervals_cover_the_exact_value_at_about_their_level() {
    let ctx = Ctx::new();
    let h2 = support::h2(&ctx);
    let plan = energy_plan(&ctx, &h2, Commutation::QubitWise);
    let trials = 240;
    let mut covered = 0;
    for trial in 0..trials {
        let options = pe::Options {
            seed: Some(10_000 + trial),
            ..pe::Options::new(600)
        };
        let histograms = pe::sample_histograms(&ctx, &h2.state, &plan, &options).unwrap();
        let out = bootstrap::run(
            &ctx,
            &histograms,
            &Options {
                replicas: 200,
                seed: Some(trial),
                level: 0.90,
            },
            |strata| energy(&plan, strata),
        )
        .unwrap();
        let interval = out.intervals[0];
        if interval.lower <= h2.energy && h2.energy <= interval.upper {
            covered += 1;
        }
    }
    // Binomial(240, 0.9): mean 216, σ = 4.6. Four σ either way, which
    // also allows the percentile interval's small-sample shortfall.
    assert!((197..=235).contains(&covered), "{covered} of {trials}");
}

/// A nonlinear statistic — the energy contracted from purified density
/// matrices — gets an interval from the same call, and the replicas are
/// independent of the thread count to the bit.
#[test]
fn a_purified_energy_is_resampled_identically_at_every_thread_count() {
    let ctx = Ctx::new();
    let h2 = support::h2(&ctx);
    let set = ObservableSet::new(
        4,
        &Request {
            two_body: true,
            spatial_two_body: false,
            imaginary_parts: false,
        },
    )
    .unwrap();
    let plan = pe::plan(&ctx, set.observables(), &grouping::Options::default()).unwrap();
    let options = pe::Options {
        seed: Some(17),
        ..pe::Options::new(3_000)
    };
    let histograms = pe::sample_histograms(&ctx, &h2.state, &plan, &options).unwrap();
    let sector = Sector { alpha: 1, beta: 1 };
    let statistic = |strata: &[Vec<(usize, u64)>]| -> qemicore_common::Result<Vec<f64>> {
        let sample = pe::read_histograms(&plan, strata)?;
        let estimated = set.assemble(&sample.estimates)?;
        let two = estimated.two.as_ref().expect("requested");
        let raw = rdm::energy(&estimated.one, two, &h2.one_body, &h2.two_body)?;
        let purified = purification::run(&ctx, two, &purification::Options::new(sector))?;
        let energy = rdm::energy(&purified.one, &purified.two, &h2.one_body, &h2.two_body)?;
        Ok(vec![raw, energy])
    };
    let settings = Options {
        replicas: 40,
        seed: Some(5),
        level: 0.9,
    };
    let run = |threads: usize| {
        support::with_threads(threads, || {
            bootstrap::run(&ctx, &histograms, &settings, statistic).unwrap()
        })
    };
    let one = run(1);
    for threads in [3, 8] {
        let other = run(threads);
        for (a, b) in one.intervals.iter().zip(&other.intervals) {
            assert_eq!(bits(a), bits(b), "{threads} threads");
        }
    }
    for interval in &one.intervals {
        assert!(interval.standard_error > 0.0 && interval.lower < interval.upper);
        assert!((interval.value - h2.energy).abs() < 6.0 * interval.standard_error);
    }
    // Another seed is another resampling.
    let other = bootstrap::run(
        &ctx,
        &histograms,
        &Options {
            seed: Some(6),
            ..settings
        },
        statistic,
    )
    .unwrap();
    assert_ne!(bits(&one.intervals[0]), bits(&other.intervals[0]));
    assert_eq!(
        one.intervals[0].value.to_bits(),
        other.intervals[0].value.to_bits()
    );
}

#[test]
fn what_cannot_be_resampled_is_refused() {
    let ctx = Ctx::new();
    let strata: Vec<Vec<(u64, u64)>> = vec![vec![(0, 10), (1, 30)], vec![(2, 25)]];
    let mean = |strata: &[Vec<(u64, u64)>]| -> qemicore_common::Result<Vec<f64>> {
        Ok(strata
            .iter()
            .map(|table| {
                let n: u64 = table.iter().map(|&(_, c)| c).sum();
                table.iter().map(|&(k, c)| (k * c) as f64).sum::<f64>() / n as f64
            })
            .collect())
    };
    let field = |result: qemicore_common::Result<bootstrap::Output>| match result {
        Err(QError::InvalidInput { field, .. }) => field,
        other => panic!("expected a refusal, got {other:?}"),
    };
    let good = Options::default();
    let out = bootstrap::run(&ctx, &strata, &good, mean).unwrap();
    assert_eq!(out.intervals.len(), 2);
    // A stratum with one outcome has no spread.
    assert_eq!(out.intervals[1].standard_error, 0.0);
    assert!(out.intervals[0].standard_error > 0.0);

    let empty: Vec<Vec<(u64, u64)>> = Vec::new();
    assert_eq!(
        field(bootstrap::run(&ctx, &empty, &good, mean)),
        "bootstrap.strata"
    );
    let hollow = vec![vec![(0u64, 0u64)]];
    assert_eq!(
        field(bootstrap::run(&ctx, &hollow, &good, |_| Ok(vec![0.0]))),
        "bootstrap.strata"
    );
    for (options, name) in [
        (
            Options {
                replicas: 19,
                ..good
            },
            "bootstrap.replicas",
        ),
        (Options { level: 0.0, ..good }, "bootstrap.level"),
        (Options { level: 1.0, ..good }, "bootstrap.level"),
        (
            Options {
                level: f64::NAN,
                ..good
            },
            "bootstrap.level",
        ),
    ] {
        assert_eq!(field(bootstrap::run(&ctx, &strata, &options, mean)), name);
    }
    assert!(matches!(
        bootstrap::run(
            &ctx,
            &strata,
            &Options {
                replicas: bootstrap::MAX_REPLICAS + 1,
                ..good
            },
            mean
        ),
        Err(QError::Unsupported { .. })
    ));
    assert_eq!(
        field(bootstrap::run(&ctx, &strata, &good, |_| Ok(Vec::new()))),
        "bootstrap.statistic"
    );
    assert_eq!(
        field(bootstrap::run(&ctx, &strata, &good, |_| Ok(vec![
            f64::INFINITY
        ]))),
        "bootstrap.statistic"
    );
    // A statistic whose shape follows the counts.
    assert_eq!(
        field(bootstrap::run(&ctx, &strata, &good, |s| Ok(vec![
            0.0;
            if s[0].first().is_some_and(|&(_, c)| c == 10) {
                1
            } else {
                2
            }
        ]))),
        "bootstrap.statistic"
    );
    // An error of the statistic is the run's error, not a dropped replica.
    let failing = |s: &[Vec<(u64, u64)>]| -> qemicore_common::Result<Vec<f64>> {
        if s[0].first().is_some_and(|&(_, c)| c == 10) {
            Ok(vec![1.0])
        } else {
            Err(QError::Numeric {
                operation: "test".into(),
                message: "a replica failed".into(),
            })
        }
    };
    assert!(matches!(
        bootstrap::run(&ctx, &strata, &good, failing),
        Err(QError::Numeric { .. })
    ));
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        bootstrap::run(&cancelled, &strata, &good, mean),
        Err(QError::Cancelled { .. })
    ));
}

/// The measured coverages of the method card: 90 % intervals of the raw
/// and of the purified energy of H2 over 300 independent experiments, the
/// percentile interval and the basic one. Ignored: 300 bootstraps of a
/// purification each.
#[test]
#[ignore = "300 bootstrapped purifications a shot count: run in an optimised build"]
fn coverage_of_a_raw_and_of_a_purified_energy() {
    let ctx = Ctx::new();
    let h2 = support::h2(&ctx);
    let set = ObservableSet::new(
        4,
        &Request {
            two_body: true,
            spatial_two_body: false,
            imaginary_parts: false,
        },
    )
    .unwrap();
    let plan = pe::plan(&ctx, set.observables(), &grouping::Options::default()).unwrap();
    let sector = Sector { alpha: 1, beta: 1 };
    let statistic = |strata: &[Vec<(usize, u64)>]| -> qemicore_common::Result<Vec<f64>> {
        let sample = pe::read_histograms(&plan, strata)?;
        let estimated = set.assemble(&sample.estimates)?;
        let two = estimated.two.as_ref().expect("requested");
        let raw = rdm::energy(&estimated.one, two, &h2.one_body, &h2.two_body)?;
        let purified = purification::run(&ctx, two, &purification::Options::new(sector))?;
        let energy = rdm::energy(&purified.one, &purified.two, &h2.one_body, &h2.two_body)?;
        Ok(vec![raw, energy])
    };
    let trials = 300;
    for shots in [2_000, 20_000] {
        // Raw percentile, raw basic, purified percentile, purified basic.
        let mut covered = [0usize; 4];
        let (mut bias, mut spread) = (0.0, 0.0);
        for trial in 0..trials {
            let options = pe::Options {
                seed: Some(50_000 + trial),
                ..pe::Options::new(shots)
            };
            let histograms = pe::sample_histograms(&ctx, &h2.state, &plan, &options).unwrap();
            let out = bootstrap::run(
                &ctx,
                &histograms,
                &Options {
                    replicas: 200,
                    seed: Some(trial),
                    level: 0.90,
                },
                statistic,
            )
            .unwrap();
            let inside = |low: f64, high: f64| usize::from(low <= h2.energy && h2.energy <= high);
            let (raw, purified) = (out.intervals[0], out.intervals[1]);
            covered[0] += inside(raw.lower, raw.upper);
            covered[1] += inside(raw.basic_lower, raw.basic_upper);
            covered[2] += inside(purified.lower, purified.upper);
            covered[3] += inside(purified.basic_lower, purified.basic_upper);
            bias += purified.bias;
            spread += purified.standard_error;
        }
        println!(
            "H2, {shots} shots, {trials} experiments, 90 % intervals: raw percentile {}, raw \
             basic {}, purified percentile {}, purified basic {}; mean bootstrap bias of the \
             purified energy {:.3e}, mean bootstrap standard error {:.3e}",
            covered[0],
            covered[1],
            covered[2],
            covered[3],
            bias / trials as f64,
            spread / trials as f64
        );
    }
}
