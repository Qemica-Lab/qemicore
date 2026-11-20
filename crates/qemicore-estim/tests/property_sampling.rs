//! The property readout, statistically.
//!
//! Every tolerance is fixed in advance from the sampling distribution it
//! tests and the comment beside it says how surprising a failure would be.
//! All randomness is seeded, so a test that passes once passes always.
//!
//! The references are exact expectation values on the statevector — which
//! `property_fixture.rs` ties to the classical stack's numbers — closed
//! forms for the shot counts, and the scatter of independent repetitions for
//! the error bars and covariances.

mod property_support;
mod support;

use property_support::{fixture, small_document, small_file};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_estim::grouping::{self, Commutation};
use qemicore_estim::property::{
    self, Account, Estimator, MAX_COVARIANCE_PROPERTIES, MAX_PROPERTIES, OperatorFile, Options,
    Report, Target,
};
use qemicore_estim::stats::Confidence;
use qemicore_estim::{fermionic_shadows, pauli_estimation};
use qemicore_sim::statevector::Statevector;
use serde_json::json;
use support::{bits, with_threads};

fn grouped(shots: usize, seed: u64) -> Estimator {
    Estimator::GroupedPauli(pauli_estimation::Options {
        seed: Some(seed),
        ..pauli_estimation::Options::new(shots)
    })
}

fn shadows(snapshots: usize, batches: usize, seed: u64) -> Estimator {
    Estimator::FermionicShadows(fermionic_shadows::Options {
        snapshots,
        batches,
        seed: Some(seed),
    })
}

fn exact_values(ctx: &Ctx, state: &Statevector, file: &OperatorFile) -> Vec<f64> {
    property::run(ctx, state, file, &Options::new(Estimator::Exact))
        .expect("exact readout")
        .properties
        .iter()
        .map(|p| p.value)
        .collect()
}

fn count(account: &Account, estimator: &str, basis: Confidence, rule: &str) -> u64 {
    account
        .counts
        .iter()
        .find(|c| c.estimator == estimator && c.basis == basis && c.rule.contains(rule))
        .unwrap_or_else(|| panic!("no {estimator} count for {rule:?} in {account:?}"))
        .state_preparations
}

#[test]
fn grouped_estimates_lie_within_their_error_bars_which_shrink_as_root_n() {
    let ctx = Ctx::new();
    let fixture = fixture();
    let exact = exact_values(&ctx, &fixture.state, &fixture.file);
    let run = |shots: usize, seed: u64| -> Report {
        property::run(
            &ctx,
            &fixture.state,
            &fixture.file,
            &Options::new(grouped(shots, seed)),
        )
        .expect("grouped readout")
    };
    let (few, many) = (run(40_000, 11), run(640_000, 12));
    assert_eq!((few.estimator, few.shots), ("grouped_pauli", 40_000));
    assert!(few.settings > 1 && few.covariance.is_none());
    let mut sampled = 0;
    for ((a, b), reference) in few.properties.iter().zip(&many.properties).zip(&exact) {
        for property in [a, b] {
            let error = property.value - reference;
            if property.standard_error == 0.0 {
                // A property the state is an eigenstate of — the electron
                // number, S_z — reads the same on every shot.
                assert!(error.abs() < 1e-9, "{}: {error}", property.name);
            } else {
                // Five standard errors: 6e-7 a property under the normal
                // approximation, 58 comparisons.
                assert!(
                    error.abs() <= 5.0 * property.standard_error,
                    "{}: error {error}, standard error {}",
                    property.name,
                    property.standard_error
                );
            }
            assert!((property.measured + property.constant - property.value).abs() < 1e-12);
        }
        if a.standard_error > 0.0 {
            // Sixteen times the shots, a quarter of the error. A sample
            // standard error from n shots is itself good to about 1/√(2n),
            // well under a percent here; the allocation rounds differently
            // at the two budgets, which is the rest of the 10 % allowed.
            let ratio = b.standard_error / a.standard_error;
            assert!((0.225..=0.275).contains(&ratio), "{}: {ratio}", a.name);
            sampled += 1;
        }
    }
    assert!(
        sampled >= 20,
        "only {sampled} properties were sampled at all"
    );
    let number = &few.properties[0];
    assert_eq!(
        (number.name.as_str(), number.standard_error),
        ("electrons", 0.0)
    );
}

#[test]
fn fermionic_shadows_agree_with_grouped_measurement_within_the_combined_error() {
    let ctx = Ctx::new();
    let fixture = fixture();
    let exact = exact_values(&ctx, &fixture.state, &fixture.file);
    let snapshots = 6_000;
    let shadow = property::run(
        &ctx,
        &fixture.state,
        &fixture.file,
        &Options::new(shadows(snapshots, 1, 21)),
    )
    .expect("shadow readout");
    let pauli = property::run(
        &ctx,
        &fixture.state,
        &fixture.file,
        &Options::new(grouped(100_000, 22)),
    )
    .expect("grouped readout");
    assert_eq!(
        (shadow.estimator, shadow.shots),
        ("fermionic_shadows", snapshots)
    );
    // Sixteen Majorana operators pair off in 2 027 025 ways: almost every
    // snapshot is its own setting.
    assert!(shadow.settings > 5_900, "{} pairings", shadow.settings);

    let ladders = property::ladders(4).unwrap();
    for (((s, g), reference), operator) in shadow
        .properties
        .iter()
        .zip(&pauli.properties)
        .zip(&exact)
        .zip(&fixture.file.operators)
    {
        // Unlike a grouped reading, a shadow snapshot of a property the
        // state is an eigenstate of still scatters: every estimate has an
        // error bar.
        assert!(s.standard_error > 0.0, "{}", s.name);
        assert!(
            (s.value - reference).abs() <= 5.0 * s.standard_error,
            "{}: shadow error {}, standard error {}",
            s.name,
            s.value - reference,
            s.standard_error
        );
        let combined = s.standard_error.hypot(g.standard_error);
        assert!(
            (s.value - g.value).abs() <= 5.0 * combined,
            "{}: shadows {} against grouped {}, combined error {combined}",
            s.name,
            s.value,
            g.value
        );
        let median = s
            .median_of_means
            .expect("a shadow run reports the median of means");
        assert!((median - s.value).abs() < 1e-12, "one batch: the mean");
        assert!(g.median_of_means.is_none());
        // The reported error bar respects the module's variance bound: with
        // 6 000 snapshots a sample variance is within a few percent of the
        // true one, which the bound dominates.
        let mapped = operator.observable(&ladders).unwrap();
        let bound = fermionic_shadows::variance_bounds(std::slice::from_ref(&mapped.observable))
            .unwrap()[0]
            .variance;
        assert!(
            s.standard_error * s.standard_error <= 1.1 * bound / snapshots as f64,
            "{}",
            s.name
        );
        assert!((s.shadow_variance_bound - bound).abs() < 1e-12 * bound);
        assert!((g.shadow_variance_bound - bound).abs() < 1e-12 * bound);
        // Every string is of Majorana degree two: on eight modes its
        // squared shadow norm is C(16,2)/C(8,1) = 15, so the bound is
        // (Σ|c_k|·√15)² = 15·λ².
        assert!((bound - 15.0 * s.one_norm * s.one_norm).abs() < 1e-9 * bound);
    }
}

/// The quantile `z` with `P(|N(0,1)| > z) = 0.05`.
const Z_95: f64 = 1.959_963_984_540_054;

#[test]
fn the_account_predicts_the_shots_that_reach_a_target() {
    let ctx = Ctx::new();
    let fixture = fixture();
    // A charge to 0.01 e and a dipole component to 0.01 e·a₀, each costed
    // alone.
    for (name, epsilon) in [("mulliken_charge_0", 0.01), ("dipole_z", 0.01)] {
        let file = fixture.file.select(&[name]).unwrap();
        let exact = exact_values(&ctx, &fixture.state, &file)[0];
        let options = Options {
            targets: vec![Target {
                name: name.into(),
                epsilon,
            }],
            ..Options::new(Estimator::Exact)
        };
        let report = property::run(&ctx, &fixture.state, &file, &options).unwrap();
        let property = &report.properties[0];
        let account = property.account.as_ref().expect("a target has an account");
        assert_eq!(account.properties, vec![name.to_string()]);
        assert_eq!(
            (account.epsilons[0], account.failure_probability),
            (epsilon, 0.05)
        );
        assert!(
            report.joint_account.is_none(),
            "one target has no joint account"
        );

        // Closed forms. One observable under the weight-proportional
        // allocation: Σ_g λ_g²/f_g = λ², so Hoeffding asks 2 ln(2/δ) λ²/ε²,
        // rounded up group by group.
        let lambda = property.one_norm;
        let hoeffding = count(account, "grouped_pauli", Confidence::Bound, "Hoeffding");
        let formula = 2.0 * (2.0f64 / 0.05).ln() * lambda * lambda / (epsilon * epsilon);
        let slack = account.grouped_settings as f64 + 1.0;
        assert!(
            hoeffding as f64 >= formula.floor() && hoeffding as f64 <= formula + slack,
            "{name}: {hoeffding} against {formula}"
        );
        // Median of means with V = 15 λ²: ⌈4V/ε²⌉ per batch, ⌈8 ln(1/δ)⌉ = 24
        // batches.
        let median = count(
            account,
            "fermionic_shadows",
            Confidence::Bound,
            "median of means",
        );
        assert_eq!(median % 24, 0);
        let batch = 4.0 * 15.0 * lambda * lambda / (epsilon * epsilon);
        assert!(((median / 24) as f64 - batch.ceil()).abs() <= 1.0 + 1e-9 * batch);
        assert!((account.shadow_variance_bound - batch / 4.0).abs() < 1e-9 * batch);
        let bernstein = count(account, "fermionic_shadows", Confidence::Bound, "Bernstein");
        assert!(bernstein < median, "Bernstein is the tighter bound here");
        // No shadow run was made, so there is no shadow estimate.
        assert!(
            !account
                .counts
                .iter()
                .any(|c| c.estimator == "fermionic_shadows" && c.basis == Confidence::Estimate)
        );

        // The estimate is far below the bound, and it is the one that is
        // tight: at that many shots the standard error is ε/z.
        let clt = count(
            account,
            "grouped_pauli",
            Confidence::Estimate,
            "central limit",
        );
        assert!(clt < hoeffding / 2, "{name}: {clt} against {hoeffding}");
        let shots = usize::try_from(clt).unwrap();
        let seeds = 40;
        let (mut hits, mut scaled) = (0, 0.0);
        for seed in 0..seeds {
            let run = property::run(
                &ctx,
                &fixture.state,
                &file,
                &Options::new(grouped(shots, 1000 + seed)),
            )
            .unwrap();
            let estimate = &run.properties[0];
            hits += usize::from((estimate.value - exact).abs() <= epsilon);
            scaled += Z_95 * estimate.standard_error / epsilon;
        }
        // z·SE/ε = 1 by construction of the count; the sample standard
        // error is good to a percent and the group rounding to less.
        let mean = scaled / seeds as f64;
        assert!((0.95..=1.05).contains(&mean), "{name}: z·SE/ε = {mean}");
        // Each run is within ε with probability 0.95: 40 runs give 38 on
        // average, and 33 or fewer with probability below 1e-3.
        assert!(hits >= 34, "{name}: {hits} of {seeds} runs within ε");

        // The bound is sufficient: at the Hoeffding count every run is
        // within ε, with room to spare.
        let shots = usize::try_from(hoeffding).unwrap();
        for seed in 0..3 {
            let run = property::run(
                &ctx,
                &fixture.state,
                &file,
                &Options::new(grouped(shots, 2000 + seed)),
            )
            .unwrap();
            assert!((run.properties[0].value - exact).abs() <= epsilon);
        }
    }
}

#[test]
fn the_shadow_counts_reach_their_target_and_the_joint_account_covers_all() {
    let ctx = Ctx::new();
    let state = support::h2(&ctx).state;
    let file = small_file();
    let exact = exact_values(&ctx, &state, &file);
    let targets = vec![
        Target {
            name: "mixing".into(),
            epsilon: 0.05,
        },
        Target {
            name: "left".into(),
            epsilon: 0.1,
        },
    ];
    // A pilot run supplies the variances of the shadow estimate.
    let pilot = property::run(
        &ctx,
        &state,
        &file,
        &Options {
            targets: targets.clone(),
            ..Options::new(shadows(4_000, 1, 31))
        },
    )
    .unwrap();
    assert!(
        pilot.properties[1].account.is_none(),
        "no target, no account"
    );
    let own = pilot.properties[0].account.as_ref().unwrap();
    let joint = pilot.joint_account.as_ref().expect("two targets");
    assert_eq!(
        joint.properties,
        vec!["mixing".to_string(), "left".to_string()]
    );
    assert_eq!(joint.epsilons, vec![0.05, 0.1]);
    assert!(own.variances.contains("this run's snapshots"));

    // Costing two properties at once is never cheaper than one of them.
    for (estimator, basis, rule) in [
        ("grouped_pauli", Confidence::Bound, "Hoeffding"),
        ("fermionic_shadows", Confidence::Bound, "median of means"),
        ("fermionic_shadows", Confidence::Bound, "Bernstein"),
        ("fermionic_shadows", Confidence::Estimate, "central limit"),
    ] {
        let (one, all) = (
            count(own, estimator, basis, rule),
            count(joint, estimator, basis, rule),
        );
        assert!(
            all >= one,
            "{estimator} {rule}: joint {all} below single {one}"
        );
    }

    // The rigorous shadow count: every run brings both properties within
    // their own targets.
    let bound = count(joint, "fermionic_shadows", Confidence::Bound, "Bernstein").min(count(
        joint,
        "fermionic_shadows",
        Confidence::Bound,
        "median of means",
    ));
    let snapshots = usize::try_from(bound).unwrap();
    for seed in 0..10 {
        let run = property::run(
            &ctx,
            &state,
            &file,
            &Options::new(shadows(snapshots, 1, 40 + seed)),
        )
        .unwrap();
        assert!((run.properties[0].value - exact[0]).abs() <= 0.05);
        assert!((run.properties[2].value - exact[2]).abs() <= 0.1);
    }
    // The estimate for one property alone, from the pilot's variance: 0.95
    // of runs within ε, and z·SE/ε = 1 to the precision of a variance
    // estimated from 4 000 snapshots (about 3 % in SE; 12 % is allowed).
    let clt = count(
        own,
        "fermionic_shadows",
        Confidence::Estimate,
        "central limit",
    );
    assert!(clt < bound);
    let snapshots = usize::try_from(clt).unwrap();
    let seeds = 40;
    let (mut hits, mut scaled) = (0, 0.0);
    for seed in 0..seeds {
        let run = property::run(
            &ctx,
            &state,
            &file,
            &Options::new(shadows(snapshots, 1, 60 + seed)),
        )
        .unwrap();
        let estimate = &run.properties[0];
        hits += usize::from((estimate.value - exact[0]).abs() <= 0.05);
        scaled += Z_95 * estimate.standard_error / 0.05;
    }
    let mean = scaled / seeds as f64;
    assert!((0.88..=1.12).contains(&mean), "z·SE/ε = {mean}");
    assert!(hits >= 34, "{hits} of {seeds} runs within ε");
}

/// The sample covariance matrix of the rows of `samples`.
fn scatter(samples: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let (n, width) = (samples.len() as f64, samples[0].len());
    let means: Vec<f64> = (0..width)
        .map(|k| samples.iter().map(|row| row[k]).sum::<f64>() / n)
        .collect();
    (0..width)
        .map(|a| {
            (0..width)
                .map(|b| {
                    samples
                        .iter()
                        .map(|row| (row[a] - means[a]) * (row[b] - means[b]))
                        .sum::<f64>()
                        / (n - 1.0)
                })
                .collect()
        })
        .collect()
}

/// Run `repetitions` independent readouts with covariances and compare the
/// mean reported covariance matrix with the scatter of the estimates.
fn check_covariance(
    state: &Statevector,
    file: &OperatorFile,
    estimator: impl Fn(u64) -> Estimator,
    repetitions: u64,
) -> Vec<Vec<f64>> {
    let ctx = Ctx::new();
    let width = file.operators.len();
    let mut estimates = Vec::new();
    let mut reported = vec![vec![0.0; width]; width];
    for seed in 0..repetitions {
        let options = Options {
            covariance: true,
            ..Options::new(estimator(seed))
        };
        let run = property::run(&ctx, state, file, &options).unwrap();
        let covariance = run.covariance.as_ref().expect("covariances were asked for");
        for a in 0..width {
            // The diagonal is the squared standard error, and the matrix is
            // symmetric.
            let se = run.properties[a].standard_error;
            assert!((covariance[a][a] - se * se).abs() <= 1e-12 * (1.0 + se * se));
            for b in 0..width {
                assert_eq!(covariance[a][b].to_bits(), covariance[b][a].to_bits());
                reported[a][b] += covariance[a][b] / repetitions as f64;
            }
        }
        estimates.push(run.properties.iter().map(|p| p.value).collect());
    }
    let observed = scatter(&estimates);
    for a in 0..width {
        for b in 0..width {
            // A covariance estimated from n repetitions has standard
            // deviation √((1+ρ²)/n)·σ_a σ_b, at most 0.082 σ_a σ_b for
            // n = 300; 0.3 is beyond 3.6 of those.
            let scale = (reported[a][a] * reported[b][b]).sqrt();
            assert!(
                (observed[a][b] - reported[a][b]).abs() <= 0.3 * scale,
                "({a},{b}): scatter {} against reported {}, scale {scale}",
                observed[a][b],
                reported[a][b]
            );
        }
    }
    reported
}

#[test]
fn reported_covariances_are_the_scatter_of_repeated_runs() {
    let fixture = fixture();
    // Three charges that share almost every string, and a dipole component.
    let file = fixture
        .file
        .select(&[
            "mulliken_charge_0",
            "mulliken_charge_1",
            "mulliken_charge_2",
            "dipole_z",
        ])
        .unwrap();
    let reported = check_covariance(
        &fixture.state,
        &file,
        |seed| grouped(4_000, 500 + seed),
        300,
    );
    // The charges are strongly anticorrelated, which no pair of separate
    // error bars would have said.
    let correlation = reported[0][1] / (reported[0][0] * reported[1][1]).sqrt();
    eprintln!("oxygen-hydrogen charge correlation {correlation}");
    assert!(
        correlation < -0.3,
        "oxygen-hydrogen correlation {correlation}"
    );

    // An algebraic identity the polarisation must reproduce: the three
    // charges sum to the molecular charge minus the electron number, the
    // state has a definite electron number, and under grouped measurement
    // the number is read without scatter. So each row of the charge block
    // sums to zero — in every single run, to rounding.
    let ctx = Ctx::new();
    let options = Options {
        covariance: true,
        ..Options::new(grouped(4_000, 77))
    };
    let run = property::run(&ctx, &fixture.state, &file, &options).unwrap();
    let covariance = run.covariance.unwrap();
    for (a, row) in covariance.iter().enumerate().take(3) {
        let sum: f64 = row.iter().take(3).sum();
        assert!(sum.abs() < 1e-9 * row[a], "row {a} sums to {sum}");
    }

    // The same check of the shadow estimator, on the small system where
    // repetitions are cheap.
    let state = support::h2(&ctx).state;
    check_covariance(
        &state,
        &small_file(),
        |seed| shadows(600, 1, 900 + seed),
        300,
    );
    // The exact estimator has no covariance to report.
    let options = Options {
        covariance: true,
        ..Options::new(Estimator::Exact)
    };
    let exact = property::run(&ctx, &state, &small_file(), &options).unwrap();
    assert!(exact.covariance.is_none());
}

#[test]
fn a_readout_is_bitwise_identical_at_one_two_and_eight_threads_and_seeded() {
    let fixture = fixture();
    let file = fixture
        .file
        .select(&["dipole_y", "dipole_z", "lowdin_charge_0", "mulliken_spin_0"])
        .unwrap();
    let signature = |threads: usize, estimator: Estimator| {
        with_threads(threads, || {
            let options = Options {
                covariance: true,
                targets: vec![Target {
                    name: "dipole_z".into(),
                    epsilon: 0.02,
                }],
                ..Options::new(estimator)
            };
            let report = property::run(&Ctx::new(), &fixture.state, &file, &options).unwrap();
            let mut numbers: Vec<f64> = report
                .properties
                .iter()
                .flat_map(|p| [p.value, p.standard_error, p.measured])
                .collect();
            numbers.extend(report.covariance.unwrap().into_iter().flatten());
            let counts: Vec<u64> = report.properties[1]
                .account
                .as_ref()
                .unwrap()
                .counts
                .iter()
                .map(|c| c.state_preparations)
                .collect();
            (bits(&numbers), counts, report.settings)
        })
    };
    for estimator in [grouped(20_000, 5), shadows(800, 4, 6)] {
        let one = signature(1, estimator.clone());
        assert_eq!(one, signature(2, estimator.clone()));
        assert_eq!(one, signature(8, estimator));
    }
    // Another seed is another sample.
    assert_ne!(
        signature(2, grouped(20_000, 5)).0,
        signature(2, grouped(20_000, 6)).0
    );
    // With no seed in the options the context's seed is used.
    let unseeded = Estimator::GroupedPauli(pauli_estimation::Options::new(20_000));
    let with_context_seed = |seed: u64| {
        property::run(
            &Ctx::new().with_seed(seed),
            &fixture.state,
            &file,
            &Options::new(unseeded.clone()),
        )
        .unwrap()
        .properties[0]
            .value
            .to_bits()
    };
    assert_eq!(with_context_seed(3), with_context_seed(3));
    assert_ne!(with_context_seed(3), with_context_seed(4));
}

#[test]
fn requests_the_readout_refuses() {
    let ctx = Ctx::new();
    let fixture = fixture();
    let (state, file) = (&fixture.state, &fixture.file);
    let run = |options: &Options| property::run(&ctx, state, file, options);
    let with_target = |estimator: Estimator, name: &str, epsilon: f64, delta: f64| Options {
        targets: vec![Target {
            name: name.into(),
            epsilon,
        }],
        failure_probability: delta,
        ..Options::new(estimator)
    };

    // Targets: an unknown property, a precision that is not one, a failure
    // probability that is not one, the same property twice.
    for (name, epsilon, delta) in [
        ("dipole_w", 0.01, 0.05),
        ("dipole_z", 0.0, 0.05),
        ("dipole_z", -0.01, 0.05),
        ("dipole_z", f64::NAN, 0.05),
        ("dipole_z", 0.01, 0.0),
        ("dipole_z", 0.01, 1.0),
    ] {
        assert!(
            matches!(
                run(&with_target(Estimator::Exact, name, epsilon, delta)),
                Err(QError::InvalidInput { .. })
            ),
            "{name} {epsilon} {delta}"
        );
    }
    let mut twice = with_target(Estimator::Exact, "dipole_z", 0.01, 0.05);
    twice.targets.push(twice.targets[0].clone());
    assert!(matches!(run(&twice), Err(QError::InvalidInput { .. })));
    // An explicit allocation belongs to one grouping; an account makes its
    // own.
    let fractions = Estimator::GroupedPauli(pauli_estimation::Options {
        allocation: pauli_estimation::Allocation::Fractions(vec![0.5, 0.5]),
        ..pauli_estimation::Options::new(1_000)
    });
    assert!(matches!(
        run(&with_target(fractions, "dipole_z", 0.01, 0.05)),
        Err(QError::Unsupported { .. })
    ));
    // The estimators' own refusals come through: too few shots for the
    // groups, zero shots, a single snapshot.
    for estimator in [
        grouped(3, 1),
        grouped(0, 1),
        shadows(1, 1, 1),
        shadows(10, 11, 1),
    ] {
        assert!(
            matches!(
                run(&Options::new(estimator.clone())),
                Err(QError::InvalidInput { .. })
            ),
            "{estimator:?}"
        );
    }
    // The fully commuting grouping is accepted and uses fewer settings.
    let general = Estimator::GroupedPauli(pauli_estimation::Options {
        seed: Some(9),
        grouping: grouping::Options {
            commutation: Commutation::General,
        },
        ..pauli_estimation::Options::new(40_000)
    });
    let fewer = run(&Options::new(general)).unwrap();
    let qubit_wise = run(&Options::new(grouped(40_000, 9))).unwrap();
    assert!(fewer.settings < qubit_wise.settings);
}

#[test]
fn ceilings_cancellation_and_memory() {
    let ctx = Ctx::new();
    let fixture = fixture();
    let (state, file) = (&fixture.state, &fixture.file);
    // The ceilings. Nine active orbitals are eighteen qubits.
    let mut wide = small_document();
    let nine = json!(vec![vec![0.0; 9]; 9]);
    wide["orbitals"] = json!(9);
    for operator in wide["operators"].as_array_mut().unwrap() {
        operator["alpha"] = nine.clone();
        operator["beta"] = nine.clone();
    }
    let wide = property::read(&wide.to_string()).expect("a file may be wider than a readout");
    let register = Statevector::zero(&ctx, 18).unwrap();
    assert!(matches!(
        property::run(&ctx, &register, &wide, &Options::new(Estimator::Exact)),
        Err(QError::Unsupported { .. })
    ));
    // More properties than one run estimates, and more than covariances
    // are estimated among.
    let small_state = support::h2(&ctx).state;
    let template = small_file();
    let many = |count: usize| OperatorFile {
        operators: (0..count)
            .map(|k| property::PropertyOperator {
                name: format!("p{k}"),
                ..template.operators[0].clone()
            })
            .collect(),
        ..template.clone()
    };
    assert!(matches!(
        property::run(
            &ctx,
            &small_state,
            &many(MAX_PROPERTIES + 1),
            &Options::new(Estimator::Exact)
        ),
        Err(QError::Unsupported { .. })
    ));
    assert!(
        property::run(
            &ctx,
            &small_state,
            &many(MAX_PROPERTIES),
            &Options::new(Estimator::Exact)
        )
        .is_ok()
    );
    let covariances = Options {
        covariance: true,
        ..Options::new(shadows(50, 1, 3))
    };
    assert!(matches!(
        property::run(
            &ctx,
            &small_state,
            &many(MAX_COVARIANCE_PROPERTIES + 1),
            &covariances
        ),
        Err(QError::Unsupported { .. })
    ));
    let none = OperatorFile {
        operators: Vec::new(),
        ..template.clone()
    };
    assert!(property::run(&ctx, &small_state, &none, &Options::new(Estimator::Exact)).is_err());

    // Cancellation before any work, under every estimator.
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    for estimator in [Estimator::Exact, grouped(1_000, 1), shadows(100, 1, 1)] {
        assert!(matches!(
            property::run(&cancelled, state, file, &Options::new(estimator)),
            Err(QError::Cancelled { .. })
        ));
    }
    // Memory: the observables of 29 properties over four orbitals are about
    // 90 kB; a budget of 4 kB refuses them and holds nothing afterwards.
    let tight = Ctx::new().with_memory_limit(4 << 10);
    assert!(matches!(
        property::run(&tight, state, file, &Options::new(grouped(1_000, 1))),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(tight.memory().used(), 0, "a refusal holds nothing");
    let roomy = Ctx::new().with_memory_limit(64 << 20);
    assert!(property::run(&roomy, state, file, &Options::new(grouped(40_000, 1))).is_ok());
    assert_eq!(roomy.memory().used(), 0);
}
