//! Fermionic shadows from random Majorana pairings, statistically.
//!
//! The unbiasedness of the scheme is checked as an identity over all 105
//! pairings in the module's unit tests. Here the sampled estimator is held
//! to exact expectation values and to the closed-form variance of one
//! snapshot of a string of Majorana degree `2k` on `n` modes,
//! `C(2n,2k)/C(n,k) − ⟨P⟩²`.

mod support;

use std::collections::BTreeSet;

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_estim::fermionic_shadows::{self, Options, majorana_support, shadow_norm_squared};
use qemicore_estim::measure::MAX_QUBITS;
use qemicore_estim::observable::Observable;
use qemicore_estim::rdm::{self, ObservableSet, Request};
use qemicore_estim::shadows;
use qemicore_ops::{Pauli, PauliString};
use qemicore_sim::statevector::Statevector;
use support::{bits, ceil, h2, random_real_spin_sector_state, with_threads};

fn options(snapshots: usize, batches: usize, seed: u64) -> Options {
    Options {
        snapshots,
        batches,
        seed: Some(seed),
    }
}

fn full_request() -> Request {
    Request {
        two_body: true,
        spatial_two_body: true,
        imaginary_parts: true,
    }
}

/// The distinct strings of a set of observables, each as its own observable.
fn strings_of(qubits: usize, observables: &[Observable]) -> (Vec<PauliString>, Vec<Observable>) {
    let distinct: BTreeSet<PauliString> = observables
        .iter()
        .flat_map(|o| o.terms().iter().map(|(s, _)| *s))
        .collect();
    let strings: Vec<PauliString> = distinct.into_iter().collect();
    let single = strings
        .iter()
        .map(|s| Observable::from_string(qubits, *s).unwrap())
        .collect();
    (strings, single)
}

/// Every string of the H₂ density matrices, and every matrix element, from
/// 40 000 snapshots.
#[test]
fn strings_and_matrix_elements_lie_within_their_error_bars() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let state = &molecule.state;
    let set = ObservableSet::new(4, &full_request()).unwrap();
    let (strings, mut observables) = strings_of(4, set.observables());
    let string_count = strings.len();
    observables.extend_from_slice(set.observables());
    let snapshots = 40_000;
    let report =
        fermionic_shadows::run(&ctx, state, &observables, &options(snapshots, 1, 4)).unwrap();
    // Eight Majorana operators pair off in 105 ways.
    assert!(report.settings <= 105);

    let (mut z2, mut counted) = (0.0, 0);
    for (at, string) in strings.iter().enumerate() {
        let truth = state.expectation(string).unwrap();
        let degree = majorana_support(4, string).count_ones();
        let variance = shadow_norm_squared(4, degree).unwrap() - truth * truth;
        let sigma = (variance / snapshots as f64).sqrt();
        let estimate = report.estimates[at];
        let error = estimate.value - truth;
        // Five closed-form σ for each of about 100 strings: 6e-5.
        assert!(
            error.abs() < 5.0 * sigma,
            "{}: error {error}, σ {sigma}",
            string.label(4)
        );
        // The measured single-snapshot variance against the closed form.
        // The values are 0 or ±C(2n,2k)/C(n,k), so the sample variance of
        // 40 000 snapshots is good to about two percent.
        let ratio = report.variances[at] / variance;
        assert!(
            (0.88..=1.12).contains(&ratio),
            "{}: variance ratio {ratio}",
            string.label(4)
        );
        z2 += error * error / (sigma * sigma);
        counted += 1;
    }
    let mean_z2 = z2 / f64::from(counted);
    assert!(
        (0.6..=1.5).contains(&mean_z2),
        "mean z² {mean_z2} over {counted} strings"
    );

    // The matrix elements: the rigorous variance bound holds for each, and
    // the reported error bars are of the right size on average.
    let elements = &observables[string_count..];
    let bounds = fermionic_shadows::variance_bounds(elements).unwrap();
    let (mut z2, mut counted) = (0.0, 0);
    for ((observable, estimate), bound) in elements
        .iter()
        .zip(&report.estimates[string_count..])
        .zip(&bounds)
    {
        let error = estimate.value - observable.exact(state).unwrap();
        assert!(error.abs() <= 5.0 * (bound.variance / snapshots as f64).sqrt() + 1e-12);
        assert!(estimate.standard_error.powi(2) * snapshots as f64 <= bound.variance * 1.1 + 1e-12);
        if estimate.standard_error > 0.0 {
            z2 += (error / estimate.standard_error).powi(2);
            counted += 1;
        }
    }
    let mean_z2 = z2 / f64::from(counted);
    assert!(
        (0.6..=1.5).contains(&mean_z2),
        "mean z² {mean_z2} over {counted} elements"
    );

    // Assembled, the matrices are those of a two-electron singlet to within
    // their noise.
    let assembled = set.assemble(&report.estimates[string_count..]).unwrap();
    let properties = rdm::properties(&assembled.one, assembled.two.as_ref()).unwrap();
    assert!(
        (properties.particles - 2.0).abs() < 0.2,
        "N = {}",
        properties.particles
    );
    assert!(properties.sz.abs() < 0.1);
}

/// A six-qubit state: the regime where the pairing ensemble starts to pay.
#[test]
fn a_six_qubit_density_matrix_and_the_advantage_over_pauli_shadows() {
    let ctx = Ctx::new();
    let mut rng = qemicore_sim::rng::SplitMix64::new(0xFE51_0001);
    let state = random_real_spin_sector_state(&mut rng, 6, 2, 1);
    let set = ObservableSet::new(
        6,
        &Request {
            two_body: true,
            spatial_two_body: false,
            imaginary_parts: false,
        },
    )
    .unwrap();
    let observables = set.observables();
    let snapshots = 20_000;
    let report =
        fermionic_shadows::run(&ctx, &state, observables, &options(snapshots, 1, 6)).unwrap();
    let fermionic = fermionic_shadows::variance_bounds(observables).unwrap();
    let pauli = shadows::variance_bounds(observables).unwrap();
    let (mut z2, mut counted) = (0.0, 0);
    for ((observable, estimate), bound) in observables.iter().zip(&report.estimates).zip(&fermionic)
    {
        let error = estimate.value - observable.exact(&state).unwrap();
        // 141 elements at five times a rigorous upper bound on σ.
        assert!(error.abs() <= 5.0 * (bound.variance / snapshots as f64).sqrt());
        z2 += (error / estimate.standard_error).powi(2);
        counted += 1;
    }
    let mean_z2 = z2 / f64::from(counted);
    assert!(
        (0.6..=1.5).contains(&mean_z2),
        "mean z² {mean_z2} over {counted}"
    );

    // Two elements by hand, on six modes where a degree-two string has
    // norm C(12,2)/C(6,1) = 11 and a degree-four string C(12,4)/C(6,2) = 33.
    //
    // The pair occupation Γ[0,0,1,1] = n₀n₁ = ¼(1 − Z₀ − Z₁ + Z₀Z₁):
    // fermionic (¼(2√11 + √33))²; Pauli, all three strings compatible,
    // (1/16)(3 + 3 + 9 + 2(1 + 3 + 3)) = 29/16.
    //
    // Γ[0,2,3,5] = ⟨a†₀a†₃a₅a₂⟩: sixteen strings of magnitude 1/16, eight in
    // the real part, each with X or Y on qubits 0, 2, 3, 5 and Z on 1 and
    // 4 — weight six, degree four, pairwise incompatible. Fermionic
    // (8·(1/16)·√33)² = 33/4; Pauli 8·(1/256)·3⁶.
    let operators = rdm::Operators::new(6).unwrap();
    let pair = [operators.two_body(0, 0, 1, 1).unwrap().real];
    let fermionic_pair = (2.0 * 11.0f64.sqrt() + 33.0f64.sqrt()).powi(2) / 16.0;
    assert!(
        (fermionic_shadows::variance_bounds(&pair).unwrap()[0].variance - fermionic_pair).abs()
            < 1e-12
    );
    assert!((shadows::variance_bounds(&pair).unwrap()[0].variance - 29.0 / 16.0).abs() < 1e-12);
    let exchange = [operators.two_body(0, 2, 3, 5).unwrap().real];
    assert_eq!(exchange[0].terms().len(), 8);
    assert!(exchange[0].terms().iter().all(|(s, _)| s.weight() == 6));
    assert!(
        (fermionic_shadows::variance_bounds(&exchange).unwrap()[0].variance - 33.0 / 4.0).abs()
            < 1e-12
    );
    assert!(
        (shadows::variance_bounds(&exchange).unwrap()[0].variance - 8.0 * 729.0 / 256.0).abs()
            < 1e-12
    );
    // Low-weight strings favour Pauli shadows and long Jordan–Wigner
    // strings favour the pairing ensemble; over the whole matrix the worst
    // element is cheaper under the pairing ensemble, and it is the pair
    // occupation.
    let worst = |bounds: &[qemicore_estim::snapshot::SnapshotBound]| {
        bounds.iter().fold(0.0f64, |acc, b| acc.max(b.variance))
    };
    assert!(
        (worst(&fermionic) - fermionic_pair).abs() < 1e-12,
        "{}",
        worst(&fermionic)
    );
    assert!(
        worst(&fermionic) < worst(&pauli) / 2.0,
        "{} vs {}",
        worst(&fermionic),
        worst(&pauli)
    );
    assert!((shadow_norm_squared(6, 4).unwrap() - 33.0).abs() < 1e-12);
    assert!((shadow_norm_squared(8, 4).unwrap() - 65.0).abs() < 1e-12);
    assert!((shadows::shadow_norm_squared(8) - 6561.0).abs() < 1e-9);
    let fermionic_account =
        fermionic_shadows::sample_complexity(observables, 0.05, 0.05, None).unwrap();
    let pauli_account = shadows::sample_complexity(observables, 0.05, 0.05, None).unwrap();
    assert!(fermionic_account.bound().0 < pauli_account.bound().0);
}

/// Eight qubits, where almost every snapshot is its own pairing of the
/// sixteen Majorana operators: both matrices of a four-electron state from
/// 6 000 snapshots, every component within five times the rigorous bound
/// on its standard deviation and the reported error bars of the right size.
#[test]
fn an_eight_qubit_density_matrix_lies_within_the_rigorous_bound() {
    let ctx = Ctx::new();
    let mut rng = qemicore_sim::rng::SplitMix64::new(0xFE51_0008);
    let state = random_real_spin_sector_state(&mut rng, 8, 2, 2);
    let set = ObservableSet::new(
        8,
        &Request {
            two_body: true,
            spatial_two_body: false,
            imaginary_parts: false,
        },
    )
    .unwrap();
    let observables = set.observables();
    let snapshots = 6_000;
    let report =
        fermionic_shadows::run(&ctx, &state, observables, &options(snapshots, 1, 8)).unwrap();
    assert!(
        report.settings > 5_900,
        "{} distinct pairings",
        report.settings
    );
    let bounds = fermionic_shadows::variance_bounds(observables).unwrap();
    // On eight modes a degree-two string has norm C(16,2)/C(8,1) = 15 and a
    // degree-four string C(16,4)/C(8,2) = 65. A pair occupation is bounded
    // by (¼(2√15 + √65))² = 15.62 and a four-index element, eight strings
    // of magnitude 1/16, by (8·(1/16)·√65)² = 65/4 = 16.25: on six modes
    // the pair occupation was the worst element, here the four-index one
    // has overtaken it.
    let worst = bounds.iter().fold(0.0f64, |acc, b| acc.max(b.variance));
    let pair = (2.0 * 15.0f64.sqrt() + 65.0f64.sqrt()).powi(2) / 16.0;
    assert!(pair < 65.0 / 4.0);
    assert!((worst - 65.0 / 4.0).abs() < 1e-12, "{worst}");
    let operators = rdm::Operators::new(8).unwrap();
    let occupation = [operators.two_body(0, 0, 1, 1).unwrap().real];
    assert!(
        (fermionic_shadows::variance_bounds(&occupation).unwrap()[0].variance - pair).abs() < 1e-12
    );
    let (mut z2, mut counted) = (0.0, 0);
    for ((observable, estimate), bound) in observables.iter().zip(&report.estimates).zip(&bounds) {
        let error = estimate.value - observable.exact(&state).unwrap();
        assert!(error.abs() <= 5.0 * (bound.variance / snapshots as f64).sqrt());
        if estimate.standard_error > 0.0 {
            z2 += (error / estimate.standard_error).powi(2);
            counted += 1;
        }
    }
    let mean_z2 = z2 / f64::from(counted);
    assert!(
        (0.6..=1.5).contains(&mean_z2),
        "mean z² {mean_z2} over {counted}"
    );
}

/// The root-mean-square error of a degree-two and a degree-four string
/// against `√((C(2n,2k)/C(n,k) − ⟨P⟩²)/M)` at 300, 3 000 and 30 000
/// snapshots.
#[test]
fn the_error_falls_as_the_inverse_square_root_of_the_snapshots() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let state = &molecule.state;
    let strings = [
        PauliString::single(0, Pauli::Z),
        PauliString { x: 0, z: 0b0011 },
        PauliString {
            x: 0b1111,
            z: 0b0011,
        },
    ];
    let degrees = [2, 4, 4];
    let observables: Vec<Observable> = strings
        .iter()
        .map(|s| Observable::from_string(4, *s).unwrap())
        .collect();
    let truth: Vec<f64> = strings
        .iter()
        .map(|s| state.expectation(s).unwrap())
        .collect();
    for (string, degree) in strings.iter().zip(degrees) {
        assert_eq!(majorana_support(4, string).count_ones(), degree);
    }
    let repeats = 100;
    let mut rms = vec![Vec::new(); strings.len()];
    for (level, snapshots) in [300usize, 3_000, 30_000].into_iter().enumerate() {
        let mut squares = vec![0.0; strings.len()];
        for seed in 0..repeats {
            let seed = 1000 * (level as u64 + 1) + seed;
            let report =
                fermionic_shadows::run(&ctx, state, &observables, &options(snapshots, 1, seed))
                    .unwrap();
            for (slot, (estimate, exact)) in report.estimates.iter().zip(&truth).enumerate() {
                squares[slot] += (estimate.value - exact).powi(2);
            }
        }
        for slot in 0..strings.len() {
            let variance =
                shadow_norm_squared(4, degrees[slot]).unwrap() - truth[slot] * truth[slot];
            let predicted = (variance / snapshots as f64).sqrt();
            let observed = (squares[slot] / repeats as f64).sqrt();
            // √(χ²₁₀₀/100) has standard deviation 0.071: 3.5 σ either way.
            let ratio = observed / predicted;
            assert!(
                (0.75..=1.25).contains(&ratio),
                "{} at {snapshots}: ratio {ratio}",
                strings[slot].label(4)
            );
            rms[slot].push(observed);
        }
    }
    for series in &rms {
        let decade = series[0] / series[2];
        assert!((7.0..=14.0).contains(&decade), "error fell by {decade}");
    }
}

#[test]
fn the_sample_complexity_account_is_the_stated_formulas() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let string = PauliString::single(1, Pauli::Z);
    let observables = [Observable::from_string(4, string).unwrap()];
    let truth = molecule.state.expectation(&string).unwrap();
    // Degree two on four modes: V = C(8,2)/C(4,1) = 7, |X − E X| ≤ 7 + 1.
    let bound = fermionic_shadows::variance_bounds(&observables).unwrap()[0];
    assert!((bound.variance - 7.0).abs() < 1e-12 && (bound.deviation - 8.0).abs() < 1e-12);
    let (epsilon, delta) = (0.5, 0.2);
    let account = fermionic_shadows::sample_complexity(&observables, epsilon, delta, None).unwrap();
    assert_eq!(account.median_of_means.batch_size, 112);
    assert_eq!(account.median_of_means.batches, 13);
    let bernstein =
        (2.0 * 7.0 + 2.0 * 8.0 * epsilon / 3.0) * (2.0f64 / delta).ln() / (epsilon * epsilon);
    assert_eq!(account.bernstein_snapshots, ceil(bernstein));
    assert!(account.clt_snapshots.is_none());

    // A combination: the triangle bound (Σ |c| √norm)².
    let pair = PauliString { x: 0, z: 0b1100 };
    let combination = [Observable::new(4, 0.3, &[(string, 0.5), (pair, -2.0)]).unwrap()];
    let bound = fermionic_shadows::variance_bounds(&combination).unwrap()[0];
    let root = 0.5 * 7.0f64.sqrt() + 2.0 * (70.0f64 / 6.0).sqrt();
    assert!((bound.variance - root * root).abs() < 1e-12);
    assert!((bound.deviation - (0.5 * 8.0 + 2.0 * (70.0 / 6.0 + 1.0))).abs() < 1e-12);

    // At the Bernstein count the bound allows 40 failures in 200.
    let count = usize::try_from(account.bernstein_snapshots).unwrap();
    let mut failures = 0;
    for seed in 0..200 {
        let report = fermionic_shadows::run(
            &ctx,
            &molecule.state,
            &observables,
            &options(count, 1, 300 + seed),
        )
        .unwrap();
        if (report.estimates[0].value - truth).abs() > epsilon {
            failures += 1;
        }
    }
    assert!(failures <= 40, "{failures} failures in 200");
    // With a pilot variance the central-limit estimate appears, below the
    // bounds.
    let pilot = fermionic_shadows::run(&ctx, &molecule.state, &observables, &options(20_000, 1, 1))
        .unwrap();
    let with_pilot =
        fermionic_shadows::sample_complexity(&observables, epsilon, delta, Some(&pilot.variances))
            .unwrap();
    assert!(with_pilot.clt_snapshots.unwrap() < with_pilot.bound().0);
}

#[test]
fn a_run_is_bitwise_identical_at_one_two_and_eight_threads_and_seeded() {
    let mut rng = qemicore_sim::rng::SplitMix64::new(0xFE51_0002);
    let state = random_real_spin_sector_state(&mut rng, 6, 2, 1);
    let set = ObservableSet::new(
        6,
        &Request {
            two_body: false,
            spatial_two_body: false,
            imaginary_parts: true,
        },
    )
    .unwrap();
    let run = |threads: usize, seed: u64| {
        with_threads(threads, || {
            let report = fermionic_shadows::run(
                &Ctx::new(),
                &state,
                set.observables(),
                &options(3_000, 5, seed),
            )
            .unwrap();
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
    let one = run(1, 2);
    assert_eq!(one, run(2, 2));
    assert_eq!(one, run(8, 2));
    assert_ne!(one.0, run(1, 3).0);
}

#[test]
fn refusals_ceilings_cancellation_and_memory() {
    let ctx = Ctx::new();
    let z0 = |qubits: usize| {
        [Observable::from_string(qubits, PauliString::single(0, Pauli::Z)).unwrap()]
    };
    let small = Statevector::zero(&ctx, 2).unwrap();
    assert!(matches!(
        fermionic_shadows::run(&ctx, &small, &z0(4), &options(100, 1, 1)),
        Err(QError::InvalidInput { .. })
    ));
    assert!(fermionic_shadows::run(&ctx, &small, &z0(2), &options(1, 1, 1)).is_err());
    assert!(fermionic_shadows::run(&ctx, &small, &z0(2), &options(100, 200, 1)).is_err());
    assert!(fermionic_shadows::run(&ctx, &small, &[], &options(100, 1, 1)).is_err());
    let large = Statevector::zero(&ctx, MAX_QUBITS + 1).unwrap();
    assert!(matches!(
        fermionic_shadows::run(&ctx, &large, &z0(MAX_QUBITS + 1), &options(100, 1, 1)),
        Err(QError::Unsupported { .. })
    ));
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        fermionic_shadows::run(&cancelled, &small, &z0(2), &options(100, 1, 1)),
        Err(QError::Cancelled { .. })
    ));
    let tight = Ctx::new().with_memory_limit(1 << 20);
    assert!(matches!(
        fermionic_shadows::run(&tight, &small, &z0(2), &options(30_000, 1, 1)),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(tight.memory().used(), 0);
    // |00⟩ is the vacuum: Z₀ = 1 − 2n₀ reads +1 whenever the pairing
    // contains {γ₀, γ₁}, one time in three, scaled by C(4,2)/C(2,1) = 3.
    let report = fermionic_shadows::run(&ctx, &small, &z0(2), &options(9_000, 1, 1)).unwrap();
    assert!((report.estimates[0].value - 1.0).abs() < 5.0 * report.estimates[0].standard_error);
    assert!((report.variances[0] - 2.0).abs() < 0.15, "3 − 1² = 2");
    assert_eq!(report.settings, 3);
}
