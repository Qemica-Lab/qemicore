//! The grouped-Pauli estimator, statistically.
//!
//! Every tolerance below is fixed in advance from the sampling distribution
//! it tests, and the comment beside it says what the probability of a false
//! alarm is. All randomness is seeded, so a test that passes once passes
//! always; the tolerances say how surprising a failure would have been.
//!
//! The references are exact expectation values from the statevector, and
//! exact variances from the covariance formula
//! `Σ_kl c_k c_l (⟨P_k P_l⟩ − ⟨P_k⟩⟨P_l⟩)` evaluated with `qemicore_ops`
//! string products — neither shares code with the sampling path.

mod support;

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_estim::grouping::{self, Commutation};
use qemicore_estim::measure::{MAX_QUBITS, MAX_SHOTS};
use qemicore_estim::observable::Observable;
use qemicore_estim::pauli_estimation::{
    self, Allocation, GroupVariances, MIN_GROUP_SHOTS, Options, Plan, Target,
};
use qemicore_estim::rdm::{self, ObservableSet, Request};
use qemicore_estim::readout;
use qemicore_estim::stats::{self, Confidence};
use qemicore_ops::{Pauli, PauliString};
use qemicore_qir::circuit::{Circuit, Gate};
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::statevector::{self, Statevector};
use support::{
    bits, h2, random_real_spin_sector_state, random_sector_state, spin_summed, with_threads,
};

fn options(shots: usize, seed: u64) -> Options {
    Options {
        seed: Some(seed),
        ..Options::new(shots)
    }
}

fn general() -> grouping::Options {
    grouping::Options {
        commutation: Commutation::General,
    }
}

/// `Var(Σ_{k∈g} c_k P_k)` for the part of `observable` in group `g`, from
/// string products and exact expectations.
fn covariance_variance(
    state: &Statevector,
    plan: &Plan,
    observable: &Observable,
    group: usize,
) -> f64 {
    let members: Vec<(PauliString, f64)> = observable
        .terms()
        .iter()
        .filter(|(s, _)| plan.grouping.locate(s).map(|(g, _)| g) == Some(group))
        .copied()
        .collect();
    let mut total = 0.0;
    for (a, ca) in &members {
        for (b, cb) in &members {
            let (phase, product) = a.mul(b);
            assert!(phase.im.abs() < 1e-15, "strings of one group commute");
            let joint = phase.re * state.expectation(&product).unwrap();
            total +=
                ca * cb * (joint - state.expectation(a).unwrap() * state.expectation(b).unwrap());
        }
    }
    total
}

/// The exact single-shot variances against the covariance formula, for
/// qubit-wise and fully commuting groups: this is what establishes that
/// the masks and signs of the diagonal images, and the handling of
/// covariance within a group, are right.
#[test]
fn exact_variances_are_the_covariance_formula() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(0x9A01_0001);
    let state = random_sector_state(&mut rng, 6, 3);
    let set = ObservableSet::new(
        6,
        &Request {
            two_body: true,
            spatial_two_body: true,
            imaginary_parts: true,
        },
    )
    .unwrap();
    for grouping_options in [grouping::Options::default(), general()] {
        let plan = pauli_estimation::plan(&ctx, set.observables(), &grouping_options).unwrap();
        let variances = pauli_estimation::exact_variances(&ctx, &state, &plan).unwrap();
        let mut compared = 0;
        for (g, parts) in plan.parts.iter().enumerate() {
            for (part, variance) in parts.iter().zip(&variances.values[g]) {
                // Every seventh part keeps the test quick; the stride is
                // coprime to nothing in the layout.
                if compared % 7 == 0 {
                    let reference =
                        covariance_variance(&state, &plan, &set.observables()[part.observable], g);
                    assert!(
                        (variance - reference).abs() < 1e-12,
                        "group {g}, observable {}: {variance} vs {reference}",
                        part.observable
                    );
                    // The half-range bounds the standard deviation.
                    assert!(*variance <= part.half_range * part.half_range + 1e-12);
                }
                compared += 1;
            }
        }
        assert!(compared > 100, "{compared} parts");
    }
}

struct Energy {
    state: Statevector,
    observable: Observable,
    exact: f64,
}

fn h2_energy(ctx: &Ctx) -> Energy {
    let molecule = h2(ctx);
    Energy {
        observable: Observable::from_pauli_sum(&molecule.hamiltonian).unwrap(),
        exact: molecule.energy,
        state: molecule.state,
    }
}

/// The H₂ energy from 4000 shots, 400 times over.
#[test]
fn the_energy_estimate_is_unbiased_and_its_error_bar_is_honest() {
    let ctx = Ctx::new();
    let energy = h2_energy(&ctx);
    for grouping_options in [grouping::Options::default(), general()] {
        let observables = std::slice::from_ref(&energy.observable);
        let plan = pauli_estimation::plan(&ctx, observables, &grouping_options).unwrap();
        let shots =
            pauli_estimation::allocate(&plan, 4000, &Allocation::WeightProportional).unwrap();
        assert_eq!(shots.iter().sum::<usize>(), 4000);
        let exact = pauli_estimation::exact_variances(&ctx, &energy.state, &plan).unwrap();
        let predicted = pauli_estimation::predicted_variances(&plan, &exact, &shots).unwrap()[0];
        assert!(predicted > 0.0);

        let repeats = 400;
        let (mut sum, mut squares, mut reported, mut inside) = (0.0, 0.0, 0.0, 0);
        for seed in 0..repeats {
            let sample =
                pauli_estimation::estimate(&ctx, &energy.state, &plan, &options(4000, seed))
                    .unwrap();
            let estimate = sample.estimates[0];
            let error = estimate.value - energy.exact;
            sum += error;
            squares += error * error;
            reported += estimate.standard_error.powi(2);
            // Five reported standard errors: 5.7e-7 a run, 2.3e-4 in 400.
            assert!(
                error.abs() < 5.0 * estimate.standard_error,
                "seed {seed}: error {error}, standard error {}",
                estimate.standard_error
            );
            if error.abs() < 2.0 * estimate.standard_error {
                inside += 1;
            }
        }
        let n = repeats as f64;
        // Unbiased: the mean error over 400 runs has standard deviation
        // √(predicted/400); four of those is a 6e-5 event.
        let mean = sum / n;
        assert!(
            mean.abs() < 4.0 * (predicted / n).sqrt(),
            "mean error {mean}, predicted σ {}",
            predicted.sqrt()
        );
        // The empirical variance over seeds against the predicted one. The
        // ratio is χ²₄₀₀/400, standard deviation 0.071: 3.5 σ either way.
        let ratio = squares / n / predicted;
        assert!((0.75..=1.25).contains(&ratio), "variance ratio {ratio}");
        // The reported variance is an unbiased estimate of the same number,
        // and its mean over 400 runs is far tighter than one run's.
        let reported_ratio = reported / n / predicted;
        assert!(
            (0.95..=1.05).contains(&reported_ratio),
            "reported variance ratio {reported_ratio}"
        );
        // Two-σ coverage is 95.4 %; binomial σ over 400 runs is 1.05 %.
        let coverage = f64::from(inside) / n;
        assert!((0.91..=0.99).contains(&coverage), "coverage {coverage}");
    }
}

/// The root-mean-square error against `√(Σ_g σ_g²/n_g)` at 500, 5 000 and
/// 50 000 shots: the predicted value at each, and a factor of ten across
/// the factor of a hundred.
#[test]
fn the_error_falls_as_the_inverse_square_root_of_the_shots() {
    let ctx = Ctx::new();
    let energy = h2_energy(&ctx);
    let plan = pauli_estimation::plan(
        &ctx,
        std::slice::from_ref(&energy.observable),
        &grouping::Options::default(),
    )
    .unwrap();
    let exact = pauli_estimation::exact_variances(&ctx, &energy.state, &plan).unwrap();
    let repeats = 100;
    let mut rms = Vec::new();
    for (level, shots) in [500usize, 5_000, 50_000].into_iter().enumerate() {
        let allocation =
            pauli_estimation::allocate(&plan, shots, &Allocation::WeightProportional).unwrap();
        let predicted =
            pauli_estimation::predicted_variances(&plan, &exact, &allocation).unwrap()[0];
        let mut squares = 0.0;
        for seed in 0..repeats {
            let seed = 1000 * (level as u64 + 1) + seed;
            let sample =
                pauli_estimation::estimate(&ctx, &energy.state, &plan, &options(shots, seed))
                    .unwrap();
            squares += (sample.estimates[0].value - energy.exact).powi(2);
        }
        let observed = (squares / repeats as f64).sqrt();
        // √(χ²₁₀₀/100) has standard deviation 0.071: 3.5 σ either way.
        let ratio = observed / predicted.sqrt();
        assert!(
            (0.75..=1.25).contains(&ratio),
            "{shots} shots: ratio {ratio}"
        );
        rms.push(observed);
    }
    let decade = rms[0] / rms[2];
    assert!(
        (7.0..=14.0).contains(&decade),
        "error fell by {decade}, not 10"
    );
}

/// Both reduced density matrices of a six-qubit state from one run, every
/// component against its exact value.
#[test]
fn every_element_of_both_matrices_lies_within_its_error_bar() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(0x9A01_0002);
    let state = random_real_spin_sector_state(&mut rng, 6, 2, 1);
    let exact = rdm::run(&ctx, &state, &rdm::Options::default()).unwrap();
    let set = ObservableSet::new(
        6,
        &Request {
            two_body: true,
            spatial_two_body: true,
            imaginary_parts: true,
        },
    )
    .unwrap();
    let observables = set.observables();
    let plan = pauli_estimation::plan(&ctx, observables, &grouping::Options::default()).unwrap();
    let shots = 600 * plan.groups();
    let run_options = Options {
        allocation: Allocation::Uniform,
        ..options(shots, 77)
    };
    let sample = pauli_estimation::estimate(&ctx, &state, &plan, &run_options).unwrap();
    assert_eq!(sample.total_shots, shots);
    let variances = pauli_estimation::exact_variances(&ctx, &state, &plan).unwrap();
    let predicted =
        pauli_estimation::predicted_variances(&plan, &variances, &sample.shots).unwrap();

    let (mut z2, mut counted) = (0.0, 0);
    for ((observable, estimate), variance) in
        observables.iter().zip(&sample.estimates).zip(&predicted)
    {
        let truth = observable.exact(&state).unwrap();
        let error = estimate.value - truth;
        // Five exact standard deviations for each of a few hundred
        // components: 5.7e-7 each, under 3e-4 together.
        assert!(
            error.abs() <= 5.0 * variance.sqrt() + 1e-12,
            "error {error} against σ {}",
            variance.sqrt()
        );
        // The reported error bar against the exact one, where there is
        // noise to speak of: the sample variance of 600 shots is within a
        // factor of two of the truth except with negligible probability.
        if *variance > 1e-6 {
            let ratio = estimate.standard_error.powi(2) / variance;
            assert!((0.4..=2.5).contains(&ratio), "error-bar ratio {ratio}");
            z2 += error * error / estimate.standard_error.powi(2);
            counted += 1;
        }
    }
    assert!(counted > 100, "{counted} noisy components");
    // The mean squared z-score is one in expectation. The components share
    // shots and are correlated, so the tolerance is wider than 1/√counted.
    let mean_z2 = z2 / f64::from(counted);
    assert!((0.7..=1.4).contains(&mean_z2), "mean z² {mean_z2}");

    // The assembled matrices against the exact ones, and the readout.
    let assembled = set.assemble(&sample.estimates).unwrap();
    let two = assembled.two.as_ref().unwrap();
    let two_error = assembled.two_error.as_ref().unwrap();
    let exact_two = exact.two.as_ref().unwrap();
    let mut worst: f64 = 0.0;
    for at in 0..6usize.pow(4) {
        let error = (two.re[at] - exact_two.re[at]).abs();
        worst = worst.max(error);
        assert!(error <= 6.0 * two_error.re[at] + 1e-12, "Γ entry {at}");
    }
    assert!(worst > 1e-4 && worst < 0.25, "largest error {worst}");
    let spatial = readout::spatial_one(&assembled.one, Some(&assembled.one_error)).unwrap();
    let exact_spatial = readout::spatial_one(&exact.one, None).unwrap();
    for at in 0..9 {
        assert!(
            (spatial.alpha[at] - exact_spatial.alpha[at]).abs()
                <= 6.0 * spatial.alpha_error[at] + 1e-12
        );
        assert!(
            (spatial.beta[at] - exact_spatial.beta[at]).abs()
                <= 6.0 * spatial.beta_error[at] + 1e-12
        );
    }
    // The state is real with definite S_z, so the imaginary parts and the
    // α–β blocks are exactly zero; their estimates are noise, and the
    // readout reports how large next to how uncertain.
    assert!(exact_spatial.dropped.max_spin_mixing < 1e-14);
    assert!(spatial.dropped.max_spin_mixing <= 6.0 * spatial.dropped.max_standard_error);
    assert!(spatial.dropped.max_imaginary <= 6.0 * spatial.dropped.max_standard_error);
    assert!(spatial.dropped.max_standard_error > 0.0);
    let exact_spin_summed = spin_summed(3, |i, j, k, l| exact_two.get(i, j, k, l).re);
    let estimated = assembled.spatial_two.as_ref().unwrap();
    for ((value, error), truth) in estimated
        .values
        .iter()
        .zip(&estimated.errors)
        .zip(&exact_spin_summed)
    {
        assert!((value - truth).abs() <= 6.0 * error + 1e-12, "spatial Γ");
    }
    // The estimated matrices violate the necessary conditions only at the
    // scale of their noise.
    let checks = rdm::checks(&ctx, &assembled.one, assembled.two.as_ref()).unwrap();
    assert!((checks.trace - 3.0).abs() < 0.2);
    assert!(
        checks.violations(0.5).is_empty(),
        "{:?}",
        checks.violations(0.5)
    );
    assert!(checks.hermiticity < 1e-15, "symmetry fill is exact");
}

/// Eight qubits: the 442 real components of both matrices of a
/// four-electron state from 316 qubit-wise groups.
#[test]
fn an_eight_qubit_two_particle_matrix_lies_within_its_error_bars() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(0x9A01_0008);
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
    assert_eq!(observables.len(), 36 + 28 * 29 / 2);
    let plan = pauli_estimation::plan(&ctx, observables, &grouping::Options::default()).unwrap();
    let run_options = Options {
        allocation: Allocation::Uniform,
        ..options(400 * plan.groups(), 8)
    };
    let sample = pauli_estimation::estimate(&ctx, &state, &plan, &run_options).unwrap();
    let variances = pauli_estimation::exact_variances(&ctx, &state, &plan).unwrap();
    let predicted =
        pauli_estimation::predicted_variances(&plan, &variances, &sample.shots).unwrap();
    let (mut z2, mut counted) = (0.0, 0);
    for ((observable, estimate), variance) in
        observables.iter().zip(&sample.estimates).zip(&predicted)
    {
        let error = estimate.value - observable.exact(&state).unwrap();
        // 442 components at five exact σ: 2.5e-4.
        assert!(
            error.abs() <= 5.0 * variance.sqrt() + 1e-12,
            "error {error}"
        );
        if *variance > 1e-6 {
            z2 += error * error / variance;
            counted += 1;
        }
    }
    let mean_z2 = z2 / f64::from(counted);
    assert!(
        (0.7..=1.4).contains(&mean_z2),
        "mean z² {mean_z2} over {counted}"
    );
}

/// The same check through fully commuting groups, which read strings
/// through entangling circuits with signs: the one-particle matrix and the
/// spin observables of a complex state.
#[test]
fn fully_commuting_groups_estimate_within_their_error_bars() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(0x9A01_0003);
    let state = random_sector_state(&mut rng, 6, 3);
    let set = ObservableSet::new(
        6,
        &Request {
            two_body: false,
            spatial_two_body: false,
            imaginary_parts: true,
        },
    )
    .unwrap();
    let mut observables = set.observables().to_vec();
    observables.push(rdm::number_observable(6).unwrap());
    observables.push(rdm::sz_observable(6).unwrap());
    observables.push(rdm::spin_squared_observable(6).unwrap());
    let qubit_wise =
        pauli_estimation::plan(&ctx, &observables, &grouping::Options::default()).unwrap();
    let plan = pauli_estimation::plan(&ctx, &observables, &general()).unwrap();
    assert!(plan.groups() < qubit_wise.groups());
    let shots = 2000 * plan.groups();
    let sample = pauli_estimation::estimate(&ctx, &state, &plan, &options(shots, 5)).unwrap();
    let variances = pauli_estimation::exact_variances(&ctx, &state, &plan).unwrap();
    let predicted =
        pauli_estimation::predicted_variances(&plan, &variances, &sample.shots).unwrap();
    for ((observable, estimate), variance) in
        observables.iter().zip(&sample.estimates).zip(&predicted)
    {
        let error = estimate.value - observable.exact(&state).unwrap();
        // 39 observables at five σ: 2e-5.
        assert!(
            error.abs() <= 5.0 * variance.sqrt() + 1e-12,
            "error {error}"
        );
    }
    // Every string estimate against its exact expectation: six exact
    // standard deviations, √((1 − ⟨P⟩²)/n).
    for (string, estimate) in &sample.strings {
        let exact = state.expectation(string).unwrap();
        let (group, _) = plan.grouping.locate(string).unwrap();
        let sigma = ((1.0 - exact * exact).max(0.0) / sample.shots[group] as f64).sqrt();
        assert!((estimate.value - exact).abs() <= 6.0 * sigma + 1e-12);
    }
    // The state has exactly three particles. The number operator alone is
    // one group of Z strings, its value is the same on every shot, and the
    // estimate says so: three, with no error bar.
    let number = [rdm::number_observable(6).unwrap()];
    let report = pauli_estimation::run(&ctx, &state, &number, &options(50, 1)).unwrap();
    assert_eq!(report.plan.groups(), 1);
    let estimate = report.sample.estimates[0];
    assert!((estimate.value - 3.0).abs() < 1e-12 && estimate.standard_error < 1e-12);
}

/// The a-priori counts against what the estimator then does.
#[test]
fn the_sample_complexity_account_predicts_the_shots_to_precision() {
    let ctx = Ctx::new();
    let energy = h2_energy(&ctx);
    let plan = pauli_estimation::plan(
        &ctx,
        std::slice::from_ref(&energy.observable),
        &grouping::Options::default(),
    )
    .unwrap();
    let exact = pauli_estimation::exact_variances(&ctx, &energy.state, &plan).unwrap();
    let target = Target {
        epsilon: 0.02,
        failure_probability: 0.1,
        allocation: Allocation::WeightProportional,
    };
    let account = pauli_estimation::sample_complexity(&plan, &target, Some(&exact)).unwrap();
    assert_eq!(account.observables, 1);
    assert_eq!(account.hoeffding.basis, Confidence::Bound);
    let clt = account.clt.as_ref().unwrap();
    assert_eq!(clt.basis, Confidence::Estimate);

    // The formulas, by hand. Weight-proportional allocation of a single
    // observable makes the worst-case factor λ².
    let lambda = energy.observable.one_norm();
    assert!((account.worst_case_factor - lambda * lambda).abs() < 1e-12);
    let hoeffding = 2.0 * (2.0f64 / 0.1).ln() * lambda * lambda / 0.02f64.powi(2);
    let groups = plan.groups() as f64;
    assert!(account.hoeffding.total as f64 >= hoeffding);
    assert!(account.hoeffding.total as f64 <= hoeffding + groups);
    let z = stats::normal_two_sided_quantile(0.1).unwrap();
    let estimate = z * z * account.variance_factor.unwrap() / 0.02f64.powi(2);
    assert!(clt.total as f64 >= estimate && clt.total as f64 <= estimate + groups);
    assert!(account.hoeffding.total > clt.total);

    // At the central-limit count, the error exceeds ε about one time in
    // ten. Over 400 runs the failure count is binomial with σ = 6: within
    // four σ, and not above, since the count was rounded up.
    let fractions = Allocation::Fractions(
        clt.per_group
            .iter()
            .map(|n| *n as f64 / clt.total as f64)
            .collect(),
    );
    let mut failures = 0;
    for seed in 0..400 {
        let run_options = Options {
            allocation: fractions.clone(),
            ..options(usize::try_from(clt.total).unwrap(), 9000 + seed)
        };
        let sample = pauli_estimation::estimate(&ctx, &energy.state, &plan, &run_options).unwrap();
        if (sample.estimates[0].value - energy.exact).abs() > target.epsilon {
            failures += 1;
        }
    }
    assert!((16..=64).contains(&failures), "{failures} failures in 400");

    // At the Hoeffding count the bound promises at most one failure in ten
    // and the truth is far better: none in forty.
    for seed in 0..40 {
        let run_options = options(
            usize::try_from(account.hoeffding.total).unwrap(),
            9500 + seed,
        );
        let sample = pauli_estimation::estimate(&ctx, &energy.state, &plan, &run_options).unwrap();
        assert!((sample.estimates[0].value - energy.exact).abs() <= target.epsilon);
    }

    // A pilot run's measured variances give nearly the same estimate as the
    // exact ones: 20 000 pilot shots fix each group variance to a few
    // percent.
    let pilot =
        pauli_estimation::estimate(&ctx, &energy.state, &plan, &options(20_000, 1)).unwrap();
    let from_pilot =
        pauli_estimation::sample_complexity(&plan, &target, Some(&pilot.variances)).unwrap();
    let ratio = from_pilot.clt.unwrap().total as f64 / clt.total as f64;
    assert!((0.85..=1.15).contains(&ratio), "pilot ratio {ratio}");

    // How loose the bound is, at chemical accuracy: 1.6 mHa with δ = 0.05
    // is about ten million shots by Hoeffding and about half a million by
    // the central-limit estimate for this state, a factor near nineteen.
    let chemical = Target {
        epsilon: 1.6e-3,
        failure_probability: 0.05,
        allocation: Allocation::WeightProportional,
    };
    let at_chemical = pauli_estimation::sample_complexity(&plan, &chemical, Some(&exact)).unwrap();
    let looseness = at_chemical.hoeffding.total as f64 / at_chemical.clt.unwrap().total as f64;
    assert!((9.0e6..=1.1e7).contains(&(at_chemical.hoeffding.total as f64)));
    assert!(
        (15.0..=25.0).contains(&looseness),
        "bound over estimate {looseness}"
    );

    // Without variances there is a bound and no estimate.
    let bound_only = pauli_estimation::sample_complexity(&plan, &target, None).unwrap();
    assert!(bound_only.clt.is_none() && bound_only.variance_factor.is_none());
    assert_eq!(bound_only.hoeffding, account.hoeffding);
}

/// The max-norm target on a reduced density matrix: `L` components, a union
/// bound, and an empirical failure rate that stays under `δ`.
#[test]
fn the_max_norm_account_holds_for_a_density_matrix() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let set = ObservableSet::new(
        4,
        &Request {
            two_body: true,
            spatial_two_body: false,
            imaginary_parts: false,
        },
    )
    .unwrap();
    let plan =
        pauli_estimation::plan(&ctx, set.observables(), &grouping::Options::default()).unwrap();
    let exact = pauli_estimation::exact_variances(&ctx, &molecule.state, &plan).unwrap();
    let target = Target {
        epsilon: 0.1,
        failure_probability: 0.2,
        allocation: Allocation::Uniform,
    };
    let account = pauli_estimation::sample_complexity(&plan, &target, Some(&exact)).unwrap();
    // 10 one-body and 21 two-body real components, all with strings.
    assert_eq!(account.observables, 31);
    let clt = account.clt.as_ref().unwrap();
    assert!(account.hoeffding.total > clt.total);
    let truth: Vec<f64> = set
        .observables()
        .iter()
        .map(|o| o.exact(&molecule.state).unwrap())
        .collect();
    let mut failures = 0;
    let repeats = 200;
    for seed in 0..repeats {
        let run_options = Options {
            allocation: Allocation::Uniform,
            ..options(usize::try_from(clt.total).unwrap(), 400 + seed)
        };
        let sample =
            pauli_estimation::estimate(&ctx, &molecule.state, &plan, &run_options).unwrap();
        let worst = sample
            .estimates
            .iter()
            .zip(&truth)
            .fold(0.0f64, |acc, (e, t)| acc.max((e.value - t).abs()));
        if worst > target.epsilon {
            failures += 1;
        }
    }
    // Bonferroni is conservative, so the rate is at most δ = 0.2: 40 of
    // 200, with binomial σ = 5.7. Four σ above is 63.
    assert!(failures <= 63, "{failures} max-norm failures in {repeats}");
}

#[test]
fn allocations_are_exact_reproducible_and_optimal_where_claimed() {
    let ctx = Ctx::new();
    let energy = h2_energy(&ctx);
    let plan = pauli_estimation::plan(
        &ctx,
        std::slice::from_ref(&energy.observable),
        &grouping::Options::default(),
    )
    .unwrap();
    let groups = plan.groups();
    assert_eq!(groups, 5);
    for allocation in [Allocation::Uniform, Allocation::WeightProportional] {
        let fractions = pauli_estimation::fractions(&plan, &allocation).unwrap();
        assert!((fractions.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        for shots in [1000, 1001, 1234, 99_999] {
            let split = pauli_estimation::allocate(&plan, shots, &allocation).unwrap();
            assert_eq!(split.iter().sum::<usize>(), shots);
            for (n, f) in split.iter().zip(&fractions) {
                assert!((*n as f64 - f * shots as f64).abs() < 1.0);
            }
        }
    }
    // Uniform shares differ by at most one shot.
    let uniform = pauli_estimation::allocate(&plan, 13, &Allocation::Uniform).unwrap();
    assert_eq!(uniform, vec![3, 3, 3, 2, 2]);

    // Σ σ_g²/f_g ≥ (Σ σ_g)², with equality at f ∝ σ: the variance-optimal
    // fractions attain the Cauchy–Schwarz bound and nothing beats them.
    let exact = pauli_estimation::exact_variances(&ctx, &energy.state, &plan).unwrap();
    let sigma: Vec<f64> = exact.values.iter().map(|row| row[0].sqrt()).collect();
    let factor =
        |fractions: &[f64]| -> f64 { sigma.iter().zip(fractions).map(|(s, f)| s * s / f).sum() };
    let optimal = pauli_estimation::variance_optimal_fractions(&plan, &exact, 0).unwrap();
    let floor = sigma.iter().sum::<f64>().powi(2);
    assert!((factor(&optimal) - floor).abs() < 1e-12);
    let mut rng = SplitMix64::new(0x9A01_0004);
    let mut candidates = vec![
        pauli_estimation::fractions(&plan, &Allocation::Uniform).unwrap(),
        pauli_estimation::fractions(&plan, &Allocation::WeightProportional).unwrap(),
    ];
    for _ in 0..50 {
        let raw: Vec<f64> = (0..groups).map(|_| 0.05 + rng.next_f64()).collect();
        let total: f64 = raw.iter().sum();
        candidates.push(raw.iter().map(|r| r / total).collect());
    }
    for candidate in &candidates {
        assert!(factor(candidate) >= floor - 1e-12);
    }
    // And the account's variance factor is this function of its fractions.
    let target = Target {
        epsilon: 0.01,
        failure_probability: 0.05,
        allocation: Allocation::Fractions(optimal.clone()),
    };
    let account = pauli_estimation::sample_complexity(&plan, &target, Some(&exact)).unwrap();
    assert!((account.variance_factor.unwrap() - floor).abs() < 1e-12);

    // Explicit fractions are checked, not repaired.
    let bad = |values: Vec<f64>| {
        pauli_estimation::fractions(&plan, &Allocation::Fractions(values)).unwrap_err()
    };
    assert!(matches!(bad(vec![0.5, 0.5]), QError::InvalidInput { .. }));
    assert!(matches!(bad(vec![0.3; 5]), QError::InvalidInput { .. }));
    assert!(matches!(
        bad(vec![0.5, 0.5, 0.0, 0.0, 0.0]),
        QError::InvalidInput { .. }
    ));
    // Too few shots for a variance estimate in every group.
    assert!(matches!(
        pauli_estimation::allocate(&plan, groups * MIN_GROUP_SHOTS - 1, &Allocation::Uniform),
        Err(QError::InvalidInput { .. })
    ));
    assert!(
        pauli_estimation::allocate(&plan, groups * MIN_GROUP_SHOTS, &Allocation::Uniform).is_ok()
    );
    // Mismatched variances.
    let wrong = GroupVariances {
        values: vec![vec![1.0]],
    };
    assert!(pauli_estimation::sample_complexity(&plan, &target, Some(&wrong)).is_err());
    assert!(pauli_estimation::predicted_variances(&plan, &exact, &[1, 2]).is_err());
    assert!(pauli_estimation::variance_optimal_fractions(&plan, &exact, 3).is_err());
}

#[test]
fn a_run_is_bitwise_identical_at_one_two_and_eight_threads_and_seeded() {
    let mut rng = SplitMix64::new(0x9A01_0005);
    let state = random_sector_state(&mut rng, 6, 3);
    let set = ObservableSet::new(
        6,
        &Request {
            two_body: true,
            spatial_two_body: false,
            imaginary_parts: false,
        },
    )
    .unwrap();
    let run = |threads: usize, seed: u64, commutation: Commutation| {
        with_threads(threads, || {
            let run_options = Options {
                grouping: grouping::Options { commutation },
                allocation: Allocation::Uniform,
                ..options(40_000, seed)
            };
            let report =
                pauli_estimation::run(&Ctx::new(), &state, set.observables(), &run_options)
                    .unwrap();
            let values: Vec<f64> = report.sample.estimates.iter().map(|e| e.value).collect();
            let errors: Vec<f64> = report
                .sample
                .estimates
                .iter()
                .map(|e| e.standard_error)
                .collect();
            (bits(&values), bits(&errors), report.sample.shots)
        })
    };
    for commutation in [Commutation::QubitWise, Commutation::General] {
        let one = run(1, 3, commutation);
        assert_eq!(one, run(2, 3, commutation));
        assert_eq!(one, run(8, 3, commutation));
        assert_ne!(
            one.0,
            run(1, 4, commutation).0,
            "the seed selects the sample"
        );
    }
    // An absent seed is the context's, which is zero by default.
    let observables = set.observables();
    let from_context =
        pauli_estimation::run(&Ctx::new(), &state, observables, &Options::new(40_000)).unwrap();
    let explicit =
        pauli_estimation::run(&Ctx::new(), &state, observables, &options(40_000, 0)).unwrap();
    assert_eq!(from_context.sample, explicit.sample);
}

#[test]
fn deterministic_outcomes_have_no_error_bar_and_constants_cost_nothing() {
    let ctx = Ctx::new();
    // |+…+⟩ on twelve qubits: every X string reads +1 on every shot.
    let mut circuit = Circuit::new(12, 0).unwrap();
    for q in 0..12 {
        circuit.gate(Gate::H, &[q]).unwrap();
    }
    let plus = statevector::run(&ctx, &circuit, &statevector::Options::default())
        .unwrap()
        .state;
    let xs = PauliString { x: 0xFFF, z: 0 };
    let x3 = PauliString::single(3, Pauli::X);
    let z5 = PauliString::single(5, Pauli::Z);
    let observables = [
        Observable::new(12, 0.25, &[(xs, 2.0), (x3, -1.0)]).unwrap(),
        Observable::from_string(12, z5).unwrap(),
    ];
    let report = pauli_estimation::run(&ctx, &plus, &observables, &options(2000, 1)).unwrap();
    let first = report.sample.estimates[0];
    assert!((first.value - 1.25).abs() < 1e-12 && first.standard_error < 1e-12);
    // ⟨Z⟩ = 0 with unit variance: a real error bar of about 1/√n.
    let second = report.sample.estimates[1];
    assert!(second.value.abs() < 5.0 * second.standard_error);
    assert!(second.standard_error > 0.01 && second.standard_error < 0.1);

    // Observables that are constants need no shots at all.
    let constant = [Observable::new(12, 0.5, &[]).unwrap()];
    let report = pauli_estimation::run(&ctx, &plus, &constant, &options(10, 1)).unwrap();
    assert_eq!(report.sample.total_shots, 0);
    assert!((report.sample.estimates[0].value - 0.5).abs() < 1e-15);
    let target = Target {
        epsilon: 0.1,
        failure_probability: 0.1,
        allocation: Allocation::Uniform,
    };
    assert!(pauli_estimation::sample_complexity(&report.plan, &target, None).is_err());
}

#[test]
fn refusals_ceilings_cancellation_and_memory() {
    let ctx = Ctx::new();
    let z0 = |qubits: usize| {
        [Observable::from_string(qubits, PauliString::single(0, Pauli::Z)).unwrap()]
    };
    let small = Statevector::zero(&ctx, 2).unwrap();
    // Register mismatch, no shots, no observables.
    assert!(matches!(
        pauli_estimation::run(&ctx, &small, &z0(3), &options(100, 1)),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        pauli_estimation::run(&ctx, &small, &z0(2), &options(0, 1)),
        Err(QError::InvalidInput { .. })
    ));
    assert!(pauli_estimation::run(&ctx, &small, &[], &options(100, 1)).is_err());
    assert!(matches!(
        pauli_estimation::run(&ctx, &small, &z0(2), &options(MAX_SHOTS + 1, 1)),
        Err(QError::Unsupported { .. })
    ));
    // The qubit ceiling.
    let large = Statevector::zero(&ctx, MAX_QUBITS + 1).unwrap();
    assert!(matches!(
        pauli_estimation::run(&ctx, &large, &z0(MAX_QUBITS + 1), &options(100, 1)),
        Err(QError::Unsupported { .. })
    ));
    // A malformed target.
    let plan = pauli_estimation::plan(&ctx, &z0(2), &grouping::Options::default()).unwrap();
    let bad_target = Target {
        epsilon: 0.0,
        failure_probability: 0.1,
        allocation: Allocation::Uniform,
    };
    assert!(pauli_estimation::sample_complexity(&plan, &bad_target, None).is_err());

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        pauli_estimation::run(&cancelled, &small, &z0(2), &options(100, 1)),
        Err(QError::Cancelled { .. })
    ));

    // A rotated copy of a sixteen-qubit state is one mebibyte and its
    // cumulative table half of one: over a one-mebibyte budget.
    let sixteen = Statevector::zero(&ctx, 16).unwrap();
    let tight = Ctx::new().with_memory_limit(1 << 20);
    assert!(matches!(
        pauli_estimation::run(&tight, &sixteen, &z0(16), &options(100, 1)),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(tight.memory().used(), 0);
    let roomy = Ctx::new().with_memory_limit(64 << 20);
    let report = pauli_estimation::run(&roomy, &sixteen, &z0(16), &options(100, 1)).unwrap();
    assert!((report.sample.estimates[0].value - 1.0).abs() < 1e-15);
    assert_eq!(roomy.memory().used(), 0, "every reservation was released");
}
