//! The quantum-force cost model: its counts against the formulas they are
//! said to be, its estimate against what the estimator then does, and its
//! refusals.

mod support;

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_estim::force_cost::{self, Derivative, EXCLUDED, Estimator, Options};
use qemicore_estim::grouping::{self, Commutation};
use qemicore_estim::observable::Observable;
use qemicore_estim::pauli_estimation::{self, Allocation};
use qemicore_estim::stats::{self, Confidence};
use qemicore_estim::{fermionic_shadows, shadows};
use qemicore_ops::{PauliString, jordan_wigner};
use qemicore_sim::rng::SplitMix64;
use support::{h2, random_integrals};

fn derivative(rng: &mut SplitMix64, orbitals: usize) -> Derivative {
    let (one_body, two_body) = random_integrals(rng, orbitals);
    Derivative { one_body, two_body }
}

fn grouped(commutation: Commutation, allocation: Allocation) -> Estimator {
    Estimator::GroupedPauli {
        commutation,
        allocation,
    }
}

fn options(epsilon: f64, delta: f64, estimator: Estimator, basis: Confidence) -> Options {
    Options {
        epsilon,
        failure_probability: delta,
        estimator,
        basis,
    }
}

fn observable_of(component: &Derivative) -> Observable {
    Observable::from_pauli_sum(
        &jordan_wigner::hamiltonian(&component.one_body, &component.two_body).unwrap(),
    )
    .unwrap()
}

/// One component, grouped Pauli measurement, weight-proportional shots: the
/// Hoeffding count is `2 ln(2/δ) λ² / ε²`, rounded up group by group.
#[test]
fn the_bound_for_one_component_is_the_hoeffding_formula() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(0xF0CE_0001);
    let component = derivative(&mut rng, 2);
    let estimator = grouped(Commutation::QubitWise, Allocation::WeightProportional);
    let (epsilon, delta) = (1e-3, 0.05);
    let report = force_cost::run(
        &ctx,
        std::slice::from_ref(&component),
        None,
        &options(epsilon, delta, estimator.clone(), Confidence::Bound),
    )
    .unwrap();
    assert_eq!(report.basis, Confidence::Bound);
    assert_eq!(report.excluded, EXCLUDED);
    assert!(report.rule.contains("Hoeffding"));

    // What the report says about the component, against the operator.
    let operator = jordan_wigner::hamiltonian(&component.one_body, &component.two_body).unwrap();
    let lambda = operator.one_norm() - operator.coefficient(&PauliString::IDENTITY).abs();
    let summary = report.components[0];
    assert!((summary.one_norm - lambda).abs() < 1e-12);
    assert_eq!(summary.pauli_terms, operator.len() - 1);
    assert_eq!(report.distinct_strings, operator.len() - 1);
    assert_eq!(summary.rdm_terms, 16, "a dense random two-body derivative");
    let weight: f64 = component.two_body.iter().map(|v| v.abs()).sum();
    assert!((summary.rdm_weight - weight).abs() < 1e-12);

    let groups = report.settings.unwrap() as f64;
    let formula = 2.0 * (2.0f64 / delta).ln() * lambda * lambda / (epsilon * epsilon);
    let count = report.state_preparations as f64;
    assert!(
        count >= formula && count <= formula + groups,
        "{count} vs {formula}"
    );

    // Samples scale as 1/ε²: a tenth of the tolerance is a hundred times
    // the preparations, to within the rounding of one shot a group.
    let tighter = force_cost::run(
        &ctx,
        std::slice::from_ref(&component),
        None,
        &options(epsilon / 10.0, delta, estimator, Confidence::Bound),
    )
    .unwrap();
    let ratio = tighter.state_preparations as f64 / count;
    assert!((ratio - 100.0).abs() < 0.01, "ratio {ratio}");
}

/// Three components read from the same shots, under each estimator: the
/// counts are those of the estimator's own account, and they order as the
/// variances do.
#[test]
fn the_counts_are_the_estimators_own_accounts() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(0xF0CE_0002);
    let components: Vec<Derivative> = (0..3).map(|_| derivative(&mut rng, 2)).collect();
    let observables: Vec<Observable> = components.iter().map(observable_of).collect();
    let (epsilon, delta) = (1e-2, 0.01);
    let run = |estimator: Estimator| {
        force_cost::run(
            &ctx,
            &components,
            None,
            &options(epsilon, delta, estimator, Confidence::Bound),
        )
        .unwrap()
    };

    let one = force_cost::run(
        &ctx,
        &components[..1],
        None,
        &options(
            epsilon,
            delta,
            grouped(Commutation::QubitWise, Allocation::Uniform),
            Confidence::Bound,
        ),
    )
    .unwrap();
    let qubit_wise = run(grouped(Commutation::QubitWise, Allocation::Uniform));
    assert_eq!(qubit_wise.components.len(), 3);
    assert!(qubit_wise.state_preparations > one.state_preparations);
    let plan = pauli_estimation::plan(&ctx, &observables, &grouping::Options::default()).unwrap();
    let target = pauli_estimation::Target {
        epsilon,
        failure_probability: delta,
        allocation: Allocation::Uniform,
    };
    let account = pauli_estimation::sample_complexity(&plan, &target, None).unwrap();
    assert_eq!(qubit_wise.state_preparations, account.hoeffding.total);
    assert_eq!(qubit_wise.settings, Some(plan.groups()));
    // The union bound is over the three components.
    assert_eq!(account.observables, 3);
    let multiplier = stats::hoeffding_multiplier(3, delta);
    assert!((multiplier - 2.0 * (6.0f64 / delta).ln()).abs() < 1e-12);

    // Fully commuting groups are fewer.
    let general = run(grouped(Commutation::General, Allocation::Uniform));
    assert!(general.settings.unwrap() < qubit_wise.settings.unwrap());

    let pauli = run(Estimator::PauliShadows);
    let pauli_account = shadows::sample_complexity(&observables, epsilon, delta, None).unwrap();
    assert_eq!(pauli.state_preparations, pauli_account.bound().0);
    assert!(pauli.settings.is_none());
    let fermionic = run(Estimator::FermionicShadows);
    let fermionic_account =
        fermionic_shadows::sample_complexity(&observables, epsilon, delta, None).unwrap();
    assert_eq!(fermionic.state_preparations, fermionic_account.bound().0);
    for report in [&qubit_wise, &general, &pauli, &fermionic] {
        assert_eq!(report.basis, Confidence::Bound);
        assert!(report.state_preparations > 0);
        assert_eq!(report.distinct_strings, plan.grouping.coverage.requested);
    }
}

/// The central-limit estimate needs the state, is below the bound, and is
/// what the estimator then delivers: at that many preparations the force
/// component misses `ε_F` about one time in ten.
#[test]
fn the_estimate_is_below_the_bound_and_is_borne_out_by_sampling() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let mut rng = SplitMix64::new(0xF0CE_0003);
    let component = derivative(&mut rng, 2);
    let estimator = grouped(Commutation::QubitWise, Allocation::WeightProportional);
    let (epsilon, delta) = (0.1, 0.1);
    let components = std::slice::from_ref(&component);
    let bound = force_cost::run(
        &ctx,
        components,
        None,
        &options(epsilon, delta, estimator.clone(), Confidence::Bound),
    )
    .unwrap();
    let estimate = force_cost::run(
        &ctx,
        components,
        Some(&molecule.state),
        &options(epsilon, delta, estimator, Confidence::Estimate),
    )
    .unwrap();
    assert_eq!(estimate.basis, Confidence::Estimate);
    assert!(estimate.rule.contains("central limit"));
    assert!(estimate.state_preparations < bound.state_preparations);

    let observable = observable_of(&component);
    let truth = observable.exact(&molecule.state).unwrap();
    let shots = usize::try_from(estimate.state_preparations).unwrap();
    let mut failures = 0;
    for seed in 0..400 {
        let run_options = pauli_estimation::Options {
            seed: Some(seed),
            ..pauli_estimation::Options::new(shots)
        };
        let report = pauli_estimation::run(
            &ctx,
            &molecule.state,
            std::slice::from_ref(&observable),
            &run_options,
        )
        .unwrap();
        if (report.sample.estimates[0].value - truth).abs() > epsilon {
            failures += 1;
        }
    }
    // Binomial(400, 0.1): mean 40, σ = 6. Four σ either way.
    assert!((16..=64).contains(&failures), "{failures} failures in 400");

    // Pauli shadows take the same route with their own exact variance.
    let shadow_estimate = force_cost::run(
        &ctx,
        components,
        Some(&molecule.state),
        &options(
            epsilon,
            delta,
            Estimator::PauliShadows,
            Confidence::Estimate,
        ),
    )
    .unwrap();
    let shadow_bound = force_cost::run(
        &ctx,
        components,
        None,
        &options(epsilon, delta, Estimator::PauliShadows, Confidence::Bound),
    )
    .unwrap();
    assert!(shadow_estimate.state_preparations < shadow_bound.state_preparations);
}

#[test]
fn counts_that_would_need_an_invented_constant_are_refused() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let mut rng = SplitMix64::new(0xF0CE_0004);
    let component = derivative(&mut rng, 2);
    let components = std::slice::from_ref(&component);
    let unsupported = |state, estimator, basis| {
        let error = force_cost::run(
            &ctx,
            components,
            state,
            &options(1e-3, 0.05, estimator, basis),
        )
        .unwrap_err();
        assert!(matches!(error, QError::Unsupported { .. }), "{error}");
        error.to_string()
    };
    // No constant for an electron-number-scaling shadow bound.
    let message = unsupported(None, Estimator::NumberConservingShadows, Confidence::Bound);
    assert!(message.contains("no constant"), "{message}");
    let message = unsupported(
        Some(&molecule.state),
        Estimator::NumberConservingShadows,
        Confidence::Estimate,
    );
    assert!(message.contains("no constant"), "{message}");
    // No variances without the state.
    let message = unsupported(
        None,
        grouped(Commutation::QubitWise, Allocation::Uniform),
        Confidence::Estimate,
    );
    assert!(message.contains("none is assumed"), "{message}");
    let message = unsupported(None, Estimator::PauliShadows, Confidence::Estimate);
    assert!(message.contains("none is assumed"), "{message}");
    // No exact variance for the pairing ensemble.
    let message = unsupported(
        Some(&molecule.state),
        Estimator::FermionicShadows,
        Confidence::Estimate,
    );
    assert!(message.contains("not implemented"), "{message}");
}

#[test]
fn malformed_inputs_cancellation_and_ceilings() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(0xF0CE_0005);
    let component = derivative(&mut rng, 2);
    let estimator = || grouped(Commutation::QubitWise, Allocation::Uniform);
    let run = |components: &[Derivative], epsilon: f64, delta: f64| {
        force_cost::run(
            &ctx,
            components,
            None,
            &options(epsilon, delta, estimator(), Confidence::Bound),
        )
    };
    let invalid = |result: qemicore_common::Result<force_cost::Report>| {
        assert!(
            matches!(result, Err(QError::InvalidInput { .. })),
            "{result:?}"
        );
    };
    invalid(run(&[], 1e-3, 0.05));
    invalid(run(std::slice::from_ref(&component), 0.0, 0.05));
    invalid(run(std::slice::from_ref(&component), 1e-3, 0.0));
    invalid(run(std::slice::from_ref(&component), 1e-3, 1.0));
    // Components over different orbital counts.
    let other = derivative(&mut rng, 3);
    invalid(run(&[component.clone(), other], 1e-3, 0.05));
    // A two-body array of the wrong length, and a non-finite integral.
    let mut short = component.clone();
    short.two_body.pop();
    invalid(run(&[short], 1e-3, 0.05));
    let mut infinite = component.clone();
    infinite.two_body[3] = f64::INFINITY;
    invalid(run(&[infinite], 1e-3, 0.05));
    // A one-body derivative that is not symmetric is not Hermitian.
    let mut skewed = component.clone();
    skewed
        .one_body
        .set(0, 1, component.one_body.get(0, 1) + 0.5);
    invalid(run(&[skewed], 1e-3, 0.05));
    // A target so tight that the count does not fit is refused, not capped.
    assert!(matches!(
        run(std::slice::from_ref(&component), 1e-12, 0.05),
        Err(QError::Unsupported { .. })
    ));
    // The component ceiling.
    let many = vec![component.clone(); force_cost::MAX_COMPONENTS + 1];
    assert!(matches!(
        run(&many, 1e-3, 0.05),
        Err(QError::Unsupported { .. })
    ));

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        force_cost::run(
            &cancelled,
            std::slice::from_ref(&component),
            None,
            &options(1e-3, 0.05, estimator(), Confidence::Bound),
        ),
        Err(QError::Cancelled { .. })
    ));

    // A zero derivative has nothing to measure, and says so.
    let zero = Derivative {
        one_body: qemicore_tensor::dense::Matrix::zeros(2, 2),
        two_body: vec![0.0; 16],
    };
    invalid(run(&[zero], 1e-3, 0.05));
}
