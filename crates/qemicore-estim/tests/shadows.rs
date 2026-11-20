//! Classical shadows from random Pauli-basis measurements, statistically.
//!
//! The references are exact expectation values and the closed-form variance
//! of one snapshot of a Pauli string, `3^w − ⟨P⟩²`. Tolerances are fixed in
//! advance from the sampling distributions and each states its false-alarm
//! probability; every seed is fixed.

mod support;

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_estim::measure::MAX_QUBITS;
use qemicore_estim::observable::Observable;
use qemicore_estim::rdm::{ObservableSet, Request};
use qemicore_estim::shadows::{self, Options};
use qemicore_estim::stats::{self, Confidence};
use qemicore_ops::{Pauli, PauliString};
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::statevector::Statevector;
use support::{bits, ceil, h2, random_state, with_threads};

fn options(snapshots: usize, batches: usize, seed: u64) -> Options {
    Options {
        snapshots,
        batches,
        seed: Some(seed),
    }
}

/// Every Pauli string of weight one or two on `qubits` qubits.
fn two_local(qubits: usize) -> Vec<PauliString> {
    let paulis = [Pauli::X, Pauli::Y, Pauli::Z];
    let mut out = Vec::new();
    for a in 0..qubits {
        for pa in paulis {
            let first = PauliString::single(a, pa);
            out.push(first);
            for b in a + 1..qubits {
                for pb in paulis {
                    let second = PauliString::single(b, pb);
                    out.push(PauliString {
                        x: first.x | second.x,
                        z: first.z | second.z,
                    });
                }
            }
        }
    }
    out
}

/// All one- and two-local Pauli expectations of random four-, five- and
/// six-qubit states (66, 105 and 165 of them), at 2 000, 20 000 and 200 000
/// snapshots: every error within five exact standard deviations, the
/// normalised errors of unit size, and the error falling tenfold over the
/// hundredfold range.
#[test]
fn two_local_expectations_converge_at_the_predicted_rate() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(0x54AD_0001);
    for qubits in [4, 5, 6] {
        let state = random_state(&mut rng, qubits);
        let strings = two_local(qubits);
        assert_eq!(strings.len(), 3 * qubits + 9 * qubits * (qubits - 1) / 2);
        let observables: Vec<Observable> = strings
            .iter()
            .map(|s| Observable::from_string(qubits, *s).unwrap())
            .collect();
        let exact: Vec<f64> = strings
            .iter()
            .map(|s| state.expectation(s).unwrap())
            .collect();
        let mut rms = Vec::new();
        for (level, snapshots) in [2_000usize, 20_000, 200_000].into_iter().enumerate() {
            let report = shadows::run(
                &ctx,
                &state,
                &observables,
                &options(snapshots, 1, 10 + level as u64),
            )
            .unwrap();
            assert_eq!(report.snapshots, snapshots);
            assert!(report.settings <= 3usize.pow(u32::try_from(qubits).unwrap()));
            let (mut squares, mut z2) = (0.0, 0.0);
            for ((string, truth), estimate) in strings.iter().zip(&exact).zip(&report.estimates) {
                let variance = shadows::shadow_norm_squared(string.weight()) - truth * truth;
                let sigma = (variance / snapshots as f64).sqrt();
                let error = estimate.value - truth;
                // Five σ for each of at most 165 strings at three levels and
                // three sizes: under 1e-3 in all.
                assert!(
                    error.abs() < 5.0 * sigma,
                    "{} at {snapshots}: error {error}, σ {sigma}",
                    string.label(qubits)
                );
                squares += error * error;
                z2 += error * error / (sigma * sigma);
            }
            // The mean squared normalised error is one in expectation; the
            // strings share snapshots, so the tolerance is generous.
            let mean_z2 = z2 / strings.len() as f64;
            assert!(
                (0.6..=1.5).contains(&mean_z2),
                "mean z² {mean_z2} at {snapshots}"
            );
            rms.push((squares / strings.len() as f64).sqrt());
        }
        let decade = rms[0] / rms[2];
        assert!(
            (7.0..=14.0).contains(&decade),
            "{qubits} qubits: error fell by {decade}"
        );
    }
}

/// The variance of one snapshot, three ways: the closed form `3^w − ⟨P⟩²`,
/// the pairwise formula for a combination, and what the snapshots show.
#[test]
fn snapshot_variances_match_the_exact_formulas_and_respect_the_bounds() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let state = &molecule.state;
    let set = ObservableSet::new(
        4,
        &Request {
            two_body: true,
            spatial_two_body: true,
            imaginary_parts: false,
        },
    )
    .unwrap();
    let mut observables = set.observables().to_vec();
    observables.push(Observable::from_pauli_sum(&molecule.hamiltonian).unwrap());
    let exact = shadows::exact_variances(&ctx, state, &observables).unwrap();
    let bounds = shadows::variance_bounds(&observables).unwrap();
    for (variance, bound) in exact.iter().zip(&bounds) {
        assert!(
            *variance <= bound.variance + 1e-12,
            "{variance} > {}",
            bound.variance
        );
    }
    // A single string: the pairwise formula reduces to the closed form.
    let zz = PauliString { x: 0, z: 0b0101 };
    let single = [Observable::from_string(4, zz).unwrap()];
    let closed = 9.0 - state.expectation(&zz).unwrap().powi(2);
    assert!((shadows::exact_variances(&ctx, state, &single).unwrap()[0] - closed).abs() < 1e-12);
    assert!((shadows::variance_bounds(&single).unwrap()[0].variance - 9.0).abs() < 1e-12);

    // The empirical variance of the estimate over 300 seeds, for the energy
    // and three matrix elements, against exact/M. The ratio is χ²₃₀₀/300
    // with standard deviation 0.082: 3.5 σ either way.
    let chosen = [observables.len() - 1, 0, 12, 20];
    let snapshots = 3_000;
    let repeats = 300;
    let mut squares = vec![0.0; chosen.len()];
    let mut reported = vec![0.0; chosen.len()];
    let truth: Vec<f64> = chosen
        .iter()
        .map(|&o| observables[o].exact(state).unwrap())
        .collect();
    for seed in 0..repeats {
        let report = shadows::run(&ctx, state, &observables, &options(snapshots, 1, seed)).unwrap();
        for (slot, &o) in chosen.iter().enumerate() {
            squares[slot] += (report.estimates[o].value - truth[slot]).powi(2);
            reported[slot] += report.variances[o];
        }
    }
    for (slot, &o) in chosen.iter().enumerate() {
        let predicted = exact[o] / snapshots as f64;
        if predicted < 1e-12 {
            assert!(squares[slot] < 1e-12, "a noiseless observable was noisy");
            continue;
        }
        let ratio = squares[slot] / repeats as f64 / predicted;
        assert!(
            (0.7..=1.3).contains(&ratio),
            "observable {o}: variance ratio {ratio}"
        );
        // The reported single-snapshot variance averages to the exact one.
        let reported_ratio = reported[slot] / repeats as f64 / exact[o];
        assert!(
            (0.95..=1.05).contains(&reported_ratio),
            "reported ratio {reported_ratio}"
        );
    }
}

/// The two-particle matrix of H₂ from 60 000 snapshots, every component
/// within five exact standard deviations; and the energy contracted from
/// the estimated matrices equal to the estimate of the Hamiltonian from the
/// same snapshots, which is what linearity of the estimator requires.
#[test]
fn a_density_matrix_from_shadows_lies_within_its_error_bars() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let set = ObservableSet::new(
        4,
        &Request {
            two_body: true,
            spatial_two_body: true,
            imaginary_parts: true,
        },
    )
    .unwrap();
    let mut observables = set.observables().to_vec();
    observables.push(Observable::from_pauli_sum(&molecule.hamiltonian).unwrap());
    let exact = shadows::exact_variances(&ctx, &molecule.state, &observables).unwrap();
    let snapshots = 60_000;
    let report = shadows::run(
        &ctx,
        &molecule.state,
        &observables,
        &options(snapshots, 1, 2),
    )
    .unwrap();
    let (mut z2, mut counted) = (0.0, 0);
    for ((observable, estimate), variance) in observables.iter().zip(&report.estimates).zip(&exact)
    {
        let error = estimate.value - observable.exact(&molecule.state).unwrap();
        let sigma = (variance / snapshots as f64).sqrt();
        // About 60 components at five σ: 3e-5.
        assert!(
            error.abs() <= 5.0 * sigma + 1e-12,
            "error {error}, σ {sigma}"
        );
        // The reported error bar against the exact one. The sample
        // variance of 60 000 heavy-tailed snapshots (a weight-four string
        // reads ±81 one time in 81) is good to a few percent.
        let ratio = estimate.standard_error / sigma;
        assert!((0.8..=1.25).contains(&ratio), "error-bar ratio {ratio}");
        z2 += (error / estimate.standard_error).powi(2);
        counted += 1;
    }
    let mean_z2 = z2 / f64::from(counted);
    assert!(
        (0.6..=1.5).contains(&mean_z2),
        "mean z² {mean_z2} over {counted}"
    );

    let count = set.observables().len();
    let assembled = set.assemble(&report.estimates[..count]).unwrap();
    let spatial = assembled.spatial_two.as_ref().unwrap();
    // E = Σ h_pq Σ_σ D[qσ,pσ] + ½ Σ (pq|rs) Γ_pqrs from the estimates.
    let m = 2;
    let mut energy = 0.0;
    for p in 0..m {
        for q in 0..m {
            let one = assembled.one.re[(2 * q) * 4 + 2 * p]
                + assembled.one.re[(2 * q + 1) * 4 + 2 * p + 1];
            energy += molecule.one_body.get(p, q) * one;
        }
    }
    for (value, integral) in spatial.values.iter().zip(&molecule.two_body) {
        energy += 0.5 * integral * value;
    }
    let direct = report.estimates[count].value;
    assert!(
        (energy - direct).abs() < 1e-10,
        "contracted {energy}, direct {direct}"
    );
}

/// Median of means: equal to the mean for one batch; for fifteen batches
/// noisier than the mean by about √(π/2), the known price of a median; and
/// meeting the bound it was designed for.
#[test]
fn the_median_of_means_behaves_as_a_median_of_means() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(0x54AD_0002);
    let state = random_state(&mut rng, 4);
    let string = PauliString {
        x: 0b0011,
        z: 0b0010,
    };
    let observables = [Observable::from_string(4, string).unwrap()];
    let truth = state.expectation(&string).unwrap();

    let one_batch = shadows::run(&ctx, &state, &observables, &options(5_000, 1, 1)).unwrap();
    assert!((one_batch.median_of_means[0] - one_batch.estimates[0].value).abs() < 1e-14);

    let repeats = 400;
    let (mut mean_squares, mut median_squares) = (0.0, 0.0);
    for seed in 0..repeats {
        let report =
            shadows::run(&ctx, &state, &observables, &options(6_000, 15, 100 + seed)).unwrap();
        assert_eq!(report.batches, 15);
        mean_squares += (report.estimates[0].value - truth).powi(2);
        median_squares += (report.median_of_means[0] - truth).powi(2);
    }
    // The median of 15 near-normal batch means has variance about 1.5 times
    // the mean's (π/2 asymptotically): an RMS ratio near 1.23. Both RMS
    // values come from the same 400 runs, so the ratio is tighter than
    // either; [1.05, 1.40] is beyond three of its standard deviations.
    let ratio = (median_squares / mean_squares).sqrt();
    assert!(
        (1.05..=1.40).contains(&ratio),
        "median/mean RMS ratio {ratio}"
    );

    // The design for ε = 0.5, δ = 0.2 with the variance bound 9:
    // 4·9/0.25 = 144 per batch, ⌈8 ln 5⌉ = 13 batches.
    let account = shadows::sample_complexity(&observables, 0.5, 0.2, None).unwrap();
    assert_eq!(account.median_of_means.batch_size, 144);
    assert_eq!(account.median_of_means.batches, 13);
    assert_eq!(account.median_of_means_snapshots, 1_872);
    let mut failures = 0;
    for seed in 0..200 {
        let report =
            shadows::run(&ctx, &state, &observables, &options(1_872, 13, 700 + seed)).unwrap();
        if (report.median_of_means[0] - truth).abs() > 0.5 {
            failures += 1;
        }
    }
    // The bound allows 40 failures in 200.
    assert!(failures <= 40, "{failures} failures in 200");
}

/// The a-priori counts: the formulas by hand, the `3^k` scaling, and the
/// empirical failure rate at the Bernstein and central-limit counts.
#[test]
fn the_sample_complexity_account_predicts_the_snapshots_to_precision() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(0x54AD_0003);
    let state = random_state(&mut rng, 4);
    let string = PauliString { x: 0b1001, z: 0 };
    let observables = [Observable::from_string(4, string).unwrap()];
    let truth = state.expectation(&string).unwrap();
    let exact = shadows::exact_variances(&ctx, &state, &observables).unwrap();
    let (epsilon, delta) = (0.25, 0.1);
    let account = shadows::sample_complexity(&observables, epsilon, delta, Some(&exact)).unwrap();
    assert_eq!(account.observables, 1);
    assert!((account.variance_bound - 9.0).abs() < 1e-12);
    assert!((account.deviation_bound - 10.0).abs() < 1e-12);
    let bernstein =
        (2.0 * 9.0 + 2.0 * 10.0 * epsilon / 3.0) * (2.0f64 / delta).ln() / (epsilon * epsilon);
    assert_eq!(account.bernstein_snapshots, ceil(bernstein));
    let z = stats::normal_two_sided_quantile(delta).unwrap();
    let clt = account.clt_snapshots.unwrap();
    assert_eq!(clt, ceil(z * z * exact[0] / (epsilon * epsilon)));
    assert!(clt < account.bernstein_snapshots);
    assert_eq!(account.bound().1, Confidence::Bound);
    assert_eq!(
        account.bound().0,
        account
            .bernstein_snapshots
            .min(account.median_of_means_snapshots)
    );

    // The scaling of the bound in the weight: 3^k.
    for weight in 1..=4u32 {
        let string = PauliString {
            x: (1 << weight) - 1,
            z: 0,
        };
        let bound =
            shadows::variance_bounds(&[Observable::from_string(4, string).unwrap()]).unwrap()[0];
        assert!((bound.variance - 3.0f64.powi(i32::try_from(weight).unwrap())).abs() < 1e-12);
    }
    // And in the number of observables: logarithmic.
    let many: Vec<Observable> = two_local(4)
        .iter()
        .map(|s| Observable::from_string(4, *s).unwrap())
        .collect();
    let wide = shadows::sample_complexity(&many, epsilon, delta, None).unwrap();
    assert_eq!(wide.observables, 66);
    let expected_batches = ceil(8.0 * (66.0f64 / delta).ln());
    assert_eq!(wide.median_of_means.batches, expected_batches);

    // At the central-limit count the error exceeds ε about one time in
    // ten: binomial σ over 400 runs is 6, and four σ either side of 40.
    let mut failures = 0;
    for seed in 0..400 {
        let report = shadows::run(
            &ctx,
            &state,
            &observables,
            &options(usize::try_from(clt).unwrap(), 1, 3000 + seed),
        )
        .unwrap();
        if (report.estimates[0].value - truth).abs() > epsilon {
            failures += 1;
        }
    }
    assert!(
        (16..=64).contains(&failures),
        "{failures} failures in 400 at the CLT count"
    );
    // At the Bernstein count the bound allows 20 failures in 200.
    let mut failures = 0;
    let count = usize::try_from(account.bernstein_snapshots).unwrap();
    for seed in 0..200 {
        let report =
            shadows::run(&ctx, &state, &observables, &options(count, 1, 5000 + seed)).unwrap();
        if (report.estimates[0].value - truth).abs() > epsilon {
            failures += 1;
        }
    }
    assert!(
        failures <= 20,
        "{failures} failures in 200 at the Bernstein count"
    );

    // A pilot run's variance gives nearly the same estimate.
    let pilot = shadows::run(&ctx, &state, &observables, &options(50_000, 1, 1)).unwrap();
    let from_pilot =
        shadows::sample_complexity(&observables, epsilon, delta, Some(&pilot.variances)).unwrap();
    let ratio = from_pilot.clt_snapshots.unwrap() as f64 / clt as f64;
    assert!((0.9..=1.1).contains(&ratio), "pilot ratio {ratio}");
    assert!(shadows::sample_complexity(&observables, epsilon, delta, Some(&[1.0, 2.0])).is_err());
    assert!(shadows::sample_complexity(&observables, epsilon, delta, Some(&[-1.0])).is_err());
}

#[test]
fn a_run_is_bitwise_identical_at_one_two_and_eight_threads_and_seeded() {
    let mut rng = SplitMix64::new(0x54AD_0004);
    let state = random_state(&mut rng, 5);
    let observables: Vec<Observable> = two_local(5)
        .iter()
        .map(|s| Observable::from_string(5, *s).unwrap())
        .collect();
    let run = |threads: usize, seed: u64| {
        with_threads(threads, || {
            let report =
                shadows::run(&Ctx::new(), &state, &observables, &options(20_000, 9, seed)).unwrap();
            let values: Vec<f64> = report.estimates.iter().map(|e| e.value).collect();
            let errors: Vec<f64> = report.estimates.iter().map(|e| e.standard_error).collect();
            (
                bits(&values),
                bits(&errors),
                bits(&report.median_of_means),
                report.settings,
            )
        })
    };
    let one = run(1, 8);
    assert_eq!(one, run(2, 8));
    assert_eq!(one, run(8, 8));
    assert_ne!(one.0, run(1, 9).0);
}

#[test]
fn refusals_ceilings_cancellation_and_memory() {
    let ctx = Ctx::new();
    let z0 = |qubits: usize| {
        [Observable::from_string(qubits, PauliString::single(0, Pauli::Z)).unwrap()]
    };
    let small = Statevector::zero(&ctx, 2).unwrap();
    assert!(matches!(
        shadows::run(&ctx, &small, &z0(3), &options(100, 1, 1)),
        Err(QError::InvalidInput { .. })
    ));
    assert!(shadows::run(&ctx, &small, &z0(2), &options(1, 1, 1)).is_err());
    assert!(shadows::run(&ctx, &small, &z0(2), &options(0, 1, 1)).is_err());
    assert!(shadows::run(&ctx, &small, &z0(2), &options(100, 0, 1)).is_err());
    assert!(shadows::run(&ctx, &small, &z0(2), &options(100, 101, 1)).is_err());
    assert!(shadows::run(&ctx, &small, &[], &options(100, 1, 1)).is_err());
    let large = Statevector::zero(&ctx, MAX_QUBITS + 1).unwrap();
    assert!(matches!(
        shadows::run(&ctx, &large, &z0(MAX_QUBITS + 1), &options(100, 1, 1)),
        Err(QError::Unsupported { .. })
    ));
    assert!(shadows::sample_complexity(&z0(2), 0.0, 0.1, None).is_err());
    assert!(shadows::sample_complexity(&z0(2), 0.1, 1.0, None).is_err());

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        shadows::run(&cancelled, &small, &z0(2), &options(100, 1, 1)),
        Err(QError::Cancelled { .. })
    ));

    // The snapshot table of 30 000 snapshots is 1.4 MB, over a
    // one-mebibyte budget; so is one rotated sixteen-qubit state.
    let tight = Ctx::new().with_memory_limit(1 << 20);
    assert!(matches!(
        shadows::run(&tight, &small, &z0(2), &options(30_000, 1, 1)),
        Err(QError::MemoryExceeded { .. })
    ));
    let sixteen = Statevector::zero(&ctx, 16).unwrap();
    assert!(matches!(
        shadows::run(&tight, &sixteen, &z0(16), &options(10, 1, 1)),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(tight.memory().used(), 0);
    // |0…0⟩: Z₀ reads +1 whenever its qubit is measured in Z, one snapshot
    // in three, and the estimate 3·(1/3) is unbiased.
    let report = shadows::run(&ctx, &small, &z0(2), &options(9_000, 1, 1)).unwrap();
    assert!((report.estimates[0].value - 1.0).abs() < 5.0 * report.estimates[0].standard_error);
    assert!((report.variances[0] - 2.0).abs() < 0.15, "3¹ − 1² = 2");
}
