//! The estimate verb, held to references it does not compute: the exact
//! matrices are those of the classical CI density, the energy is the state's
//! energy by two other routes, and a sampled estimate lies within its own
//! error bar of the exact value.

mod quantum_support;

use qemicore::common::ctx::Ctx;
use qemicore::corr::active::ActiveHamiltonian;
use qemicore::corr::casci;
use qemicore::estim::force_cost;
use qemicore::estim::grouping::Commutation;
use qemicore::estim::pauli_estimation::Allocation;
use qemicore::estim::stats::Confidence;
use qemicore::ops::{Complex, fock};
use qemicore::stateprep::System;
use qemicore::tensor::dense::Matrix;
use qemicore::workflow::quantum;
use quantum_support::{
    H2, data, dump, failure, fermion, h2, h2_closed_form, number, numbers, systems,
    total_hamiltonian,
};
use serde_json::{Value, json};

/// `E = sum h_pq (alpha + beta)[q*m + p] + 1/2 sum (pq|rs) two[pqrs] + core`,
/// contracted here from the arrays of a result document in the layouts the
/// document states.
fn contracted_energy(system: &System, out: &Value) -> f64 {
    let m = system.orbitals();
    let (alpha, beta) = (
        numbers(&out["one_rdm"]["alpha"]),
        numbers(&out["one_rdm"]["beta"]),
    );
    let two = numbers(&out["two_rdm"]["values"]);
    let mut energy = system.core_energy;
    for p in 0..m {
        for q in 0..m {
            energy += system.one_body.get(p, q) * (alpha[q * m + p] + beta[q * m + p]);
        }
    }
    for (flat, value) in two.iter().enumerate() {
        energy += 0.5 * system.two_body[flat] * value;
    }
    energy
}

/// The statevector a list of determinants denotes.
fn statevector(listed: &Value, qubits: usize) -> Vec<Complex> {
    let mut out = vec![Complex::ZERO; 1 << qubits];
    for entry in listed.as_array().unwrap() {
        let index = usize::try_from(entry["index"].as_u64().unwrap()).unwrap();
        out[index] = Complex::real(number(&entry["coefficient"]));
    }
    out
}

/// **The exact estimator gives the matrices of the classical CI density.**
/// The untruncated CAS vector of an H4 chain: the spin blocks are compared
/// element by element with `qemicore_corr::casci::one_particle_density` run
/// here on the same Hamiltonian, the energy with the full-CI energy of
/// `qemicore_ops`, and the energy contracted from the reported arrays with
/// both.
#[test]
fn the_exact_estimator_reproduces_the_casci_density_and_the_state_energy() {
    let ctx = Ctx::new();
    let system = systems::hydrogen_chain(4, 1.8);
    let m = system.orbitals();
    let out = data(
        &json!({"verb": "estimate", "hamiltonian": fermion(&dump(&system)),
        "state": {"kind": "ci", "source": {"kind": "casci"}},
        "estimator": {"kind": "exact"}, "two_body": true}),
    );

    let sector = casci::Sector {
        alpha: system.alpha,
        beta: system.beta,
    };
    let reference = casci::run(
        &ctx,
        &ActiveHamiltonian {
            one_body: system.one_body.clone(),
            two_body: system.two_body.clone(),
            core_energy: system.core_energy,
        },
        sector,
    )
    .expect("the sector is small");
    let density = casci::one_particle_density(&ctx, m, sector, &reference).expect("contracts");
    for (block, matrix) in [("alpha", &density.alpha), ("beta", &density.beta)] {
        let reported = numbers(&out["one_rdm"][block]);
        for p in 0..m {
            for q in 0..m {
                assert!(
                    (reported[p * m + q] - matrix.get(p, q)).abs() < 1e-10,
                    "{block}[{p},{q}]"
                );
            }
        }
        assert!(
            numbers(&out["one_rdm"][format!("{block}_error")])
                .iter()
                .all(|e| *e == 0.0)
        );
    }

    let (exact, _) = systems::reference_ground_state(&system);
    let energy = number(&out["energy"]["value"]);
    assert!((energy - exact).abs() < 1e-9, "{energy} {exact}");
    assert!((energy - number(&out["state"]["energy"])).abs() < 1e-10);
    assert!((contracted_energy(&system, &out) - energy).abs() < 1e-9);
    assert!((number(&out["exact"]["contracted_energy"]) - energy).abs() < 1e-9);
    assert_eq!(out["energy"]["standard_error"], 0.0);
    // Four electrons, a singlet.
    assert!((number(&out["particles"]["value"]) - 4.0).abs() < 1e-10);
    assert!(number(&out["sz"]["value"]).abs() < 1e-10);
    assert!(number(&out["s_squared"]["value"]).abs() < 1e-8);
    assert_eq!(out["assumed_real"], false);
    assert_eq!(out["estimator"], "exact");
    assert_eq!(out["qubits"], 8);
    // The necessary conditions hold for a state that exists.
    let checks = &out["exact"]["checks"];
    assert!((number(&checks["trace"]) - 4.0).abs() < 1e-10);
    assert!((number(&checks["two"]["trace"]) - 12.0).abs() < 1e-9);
    assert!(number(&checks["two"]["partial_trace"]) < 1e-9);
    assert!(out["sampling"].is_null() && out["account"].is_null());

    // A truncated state is not an eigenstate, and the three energies still
    // agree: the observable's, the contraction's, and that of qemicore_ops on
    // the determinants the document lists.
    let cut = data(
        &json!({"verb": "estimate", "hamiltonian": fermion(&dump(&system)),
        "state": {"kind": "ci", "source": {"kind": "casci"}, "max_determinants": 5},
        "estimator": {"kind": "exact"}, "two_body": true}),
    );
    let energy = number(&cut["energy"]["value"]);
    let listed = statevector(&cut["state"]["determinants"], 2 * m);
    let independent = fock::expectation(&total_hamiltonian(&system), &listed).unwrap();
    assert!(energy > exact + 1e-4);
    assert!((energy - independent).abs() < 1e-9);
    assert!((contracted_energy(&system, &cut) - independent).abs() < 1e-9);
    assert!((number(&cut["state"]["energy"]) - independent).abs() < 1e-9);
}

/// Every figure of a sampled document beside the same figure of the exact
/// one: `(name, estimate, standard error, exact value)`.
fn figures(sampled: &Value, exact: &Value) -> Vec<(String, f64, f64, f64)> {
    let mut out = Vec::new();
    for name in ["particles", "sz", "s_squared", "energy"] {
        out.push((
            name.to_owned(),
            number(&sampled[name]["value"]),
            number(&sampled[name]["standard_error"]),
            number(&exact[name]["value"]),
        ));
    }
    for (block, error) in [("alpha", "alpha_error"), ("beta", "beta_error")] {
        let values = numbers(&sampled["one_rdm"][block]);
        let errors = numbers(&sampled["one_rdm"][error]);
        let reference = numbers(&exact["one_rdm"][block]);
        for (k, value) in values.iter().enumerate() {
            out.push((format!("{block}[{k}]"), *value, errors[k], reference[k]));
        }
    }
    let values = numbers(&sampled["two_rdm"]["values"]);
    let errors = numbers(&sampled["two_rdm"]["errors"]);
    let reference = numbers(&exact["two_rdm"]["values"]);
    for (k, value) in values.iter().enumerate() {
        out.push((format!("two[{k}]"), *value, errors[k], reference[k]));
    }
    out
}

/// **A sampled estimate lies within its own error bar of the exact value,
/// and the error bar shrinks as the square root of the shots.**
///
/// Sixty-odd figures from each of three estimators at fixed seeds, each held
/// to `5σ` of its exact value: under the normal approximation one figure
/// misses with probability `5.7e-7`, and all of them together with less than
/// `2e-4` — and with the seeds fixed the outcome is the same on every run.
/// A figure whose estimator has no variance on this state (the particle
/// number in the computational basis) must be exact.
#[test]
fn a_sampled_estimate_lies_within_its_error_bar_of_the_exact_value() {
    let state = json!({"kind": "ci", "source": {"kind": "casci"}, "max_determinants": 2});
    let task = |estimator: Value, seed: u64| {
        json!({"verb": "estimate", "hamiltonian": fermion(H2), "state": state,
            "estimator": estimator, "two_body": true, "seed": seed})
    };
    let exact = data(&task(json!({"kind": "exact"}), 0));
    let (closed_form, _) = h2_closed_form();
    assert!((number(&exact["energy"]["value"]) - closed_form).abs() < 1e-10);

    for (estimator, seed) in [
        (json!({"kind": "grouped_pauli", "shots": 40_000}), 11),
        (
            json!({"kind": "grouped_pauli", "commutation": "commuting", "allocation": "uniform",
                   "shots": 40_000}),
            12,
        ),
        (
            json!({"kind": "pauli_shadows", "snapshots": 40_000, "batches": 8}),
            13,
        ),
        (
            json!({"kind": "fermionic_shadows", "snapshots": 40_000}),
            14,
        ),
    ] {
        let sampled = data(&task(estimator.clone(), seed));
        let mut noisy = 0;
        for (name, value, error, reference) in figures(&sampled, &exact) {
            assert!(error >= 0.0 && error.is_finite(), "{estimator} {name}");
            assert!(
                (value - reference).abs() <= 5.0 * error + 1e-12,
                "{estimator} {name}: {value} +- {error} against {reference}"
            );
            if error > 0.0 {
                noisy += 1;
            }
        }
        // The energy is not one of the figures a basis happens to fix.
        assert!(noisy > 10, "{estimator}: {noisy} noisy figures");
        assert!(number(&sampled["energy"]["standard_error"]) > 1e-4);
        assert!(number(&sampled["energy"]["standard_error"]) < 0.05);
        assert_eq!(sampled["assumed_real"], true);
        assert!(sampled["exact"].is_null());
        assert_eq!(sampled["sampling"]["shots"], 40_000);
        assert!(sampled["sampling"]["settings"].as_u64().unwrap() >= 2);
        if estimator["kind"] == "pauli_shadows" {
            assert_eq!(sampled["sampling"]["batches"], 8);
            let median = number(&sampled["energy"]["median_of_means"]);
            assert!((median - closed_form).abs() < 0.2);
        }
    }
    // Fully commuting groups are fewer than qubit-wise ones.
    let groups = |commutation: &str| {
        data(&task(
            json!({"kind": "grouped_pauli", "commutation": commutation, "shots": 4000}),
            1,
        ))["sampling"]["settings"]
            .as_u64()
            .unwrap()
    };
    assert!(groups("commuting") < groups("qwc"));

    // Sixteen times the shots: a quarter of the error bar, to within the
    // noise of an error bar that is itself estimated.
    let error = |shots: u64| {
        number(
            &data(&task(json!({"kind": "grouped_pauli", "shots": shots}), 5))["energy"]["standard_error"],
        )
    };
    let ratio = error(4000) / error(64_000);
    assert!((3.4..4.6).contains(&ratio), "{ratio}");
}

/// **The account of a target labels every count, and scales as it must.**
/// A bound is at least the estimate it sits beside; halving `epsilon`
/// quadruples a count that goes as `1/epsilon^2`; and the exact estimator,
/// which samples nothing, is refused one.
#[test]
fn the_cost_of_a_target_is_labelled_and_scales_as_the_inverse_square() {
    let task = |estimator: Value, epsilon: f64| {
        json!({"verb": "estimate", "hamiltonian": fermion(H2), "state": {"kind": "hf"},
            "estimator": estimator, "seed": 2,
            "target": {"epsilon": epsilon, "delta": 0.05}})
    };
    for estimator in [
        json!({"kind": "grouped_pauli", "shots": 8000}),
        json!({"kind": "pauli_shadows", "snapshots": 8000}),
        json!({"kind": "fermionic_shadows", "snapshots": 8000}),
    ] {
        let account = data(&task(estimator.clone(), 0.01))["account"].take();
        let counts = account["counts"].as_array().unwrap();
        let bases: Vec<&str> = counts
            .iter()
            .map(|c| c["basis"].as_str().unwrap())
            .collect();
        assert_eq!(bases.last(), Some(&"estimate"), "{estimator}");
        assert!(bases[..bases.len() - 1].iter().all(|b| *b == "bound"));
        let estimate = counts.last().unwrap()["state_preparations"]
            .as_u64()
            .unwrap();
        for bound in &counts[..counts.len() - 1] {
            assert!(
                bound["state_preparations"].as_u64().unwrap() >= estimate,
                "{account}"
            );
        }
        assert_eq!(account["epsilon"], 0.01);
        assert_eq!(account["delta"], 0.05);
        assert!(account["observables"].as_u64().unwrap() >= 4);

        let halved = data(&task(estimator.clone(), 0.005))["account"].take();
        let first =
            |account: &Value| account["counts"][0]["state_preparations"].as_u64().unwrap() as f64;
        let ratio = first(&halved) / first(&account);
        assert!((ratio - 4.0).abs() < 0.01, "{estimator}: {ratio}");
    }
    // Refused before it has an identity: the fields name no calculation.
    let refused = quantum::execute_json(
        &Ctx::new(),
        &quantum_support::request(&task(json!({"kind": "exact"}), 0.01)),
    )
    .expect_err("the exact estimator has nothing to cost");
    assert!(refused.to_string().contains("samples nothing"), "{refused}");
}

fn h2_derivative(scale: f64) -> Value {
    let system = h2();
    let m = system.orbitals();
    let rows: Vec<Vec<f64>> = (0..m)
        .map(|p| (0..m).map(|q| scale * system.one_body.get(p, q)).collect())
        .collect();
    let two: Vec<f64> = system.two_body.iter().map(|v| scale * v).collect();
    json!({"one_body": rows, "two_body": two})
}

fn h2_derivatives(scales: &[f64]) -> Vec<force_cost::Derivative> {
    let system = h2();
    scales
        .iter()
        .map(|scale| {
            let mut one_body = Matrix::zeros(2, 2);
            for p in 0..2 {
                for q in 0..2 {
                    one_body.set(p, q, scale * system.one_body.get(p, q));
                }
            }
            force_cost::Derivative {
                one_body,
                two_body: system.two_body.iter().map(|v| scale * v).collect(),
            }
        })
        .collect()
}

/// **The force-cost sub-task passes the module's report through, and its
/// refusals too.** The derivative Hamiltonians are scaled copies of the H2
/// integrals — any symmetric arrays are a valid derivative — and the count
/// is compared with a direct call of `qemicore_estim::force_cost` on the
/// same arrays, and with the `1/epsilon^2` law of the bound.
#[test]
fn a_force_cost_is_the_modules_count_and_its_refusals_are_verbatim() {
    let task = |force: Value| {
        json!({"verb": "estimate", "hamiltonian": fermion(H2), "state": {"kind": "hf"},
            "estimator": {"kind": "exact"}, "force_cost": force})
    };
    let force = |estimator: Value, epsilon: f64, basis: &str| {
        json!({"components": [h2_derivative(0.3), h2_derivative(-0.7)],
            "epsilon": epsilon, "delta": 0.01, "estimator": estimator, "basis": basis})
    };
    let grouped = json!({"kind": "grouped_pauli"});
    let out = data(&task(force(grouped.clone(), 1e-3, "bound")));
    let report = &out["force_cost"]["report"];
    assert!(out["force_cost"]["refusal"].is_null());
    assert_eq!(report["basis"], "bound");
    assert_eq!(report["excluded"], force_cost::EXCLUDED);
    assert_eq!(report["components"].as_array().unwrap().len(), 2);

    let direct = force_cost::run(
        &Ctx::new(),
        &h2_derivatives(&[0.3, -0.7]),
        None,
        &force_cost::Options {
            epsilon: 1e-3,
            failure_probability: 0.01,
            estimator: force_cost::Estimator::GroupedPauli {
                commutation: Commutation::QubitWise,
                allocation: Allocation::WeightProportional,
            },
            basis: Confidence::Bound,
        },
    )
    .expect("a bound needs no state");
    assert_eq!(report["state_preparations"], direct.state_preparations);
    assert_eq!(report["rule"], direct.rule);
    assert_eq!(report["settings"], json!(direct.settings));
    assert!(
        (number(&report["components"][1]["one_norm"]) - direct.components[1].one_norm).abs()
            < 1e-12
    );
    // Half the tolerance, four times the preparations.
    let finer = data(&task(force(grouped.clone(), 5e-4, "bound")));
    let ratio = number(&finer["force_cost"]["report"]["state_preparations"])
        / number(&report["state_preparations"]);
    assert!((ratio - 4.0).abs() < 0.01, "{ratio}");
    // An estimate reads the variances of the state, and is not above the bound.
    let estimated = data(&task(force(grouped, 1e-3, "estimate")));
    assert_eq!(estimated["force_cost"]["report"]["basis"], "estimate");
    assert!(
        number(&estimated["force_cost"]["report"]["state_preparations"])
            <= number(&report["state_preparations"])
    );

    // The two refusals of the module: the request fails, the refusal is in
    // the data in the module's words, and the matrices are still there.
    let ctx = Ctx::new();
    for (estimator, basis, kind, confidence) in [
        (
            json!({"kind": "number_conserving_shadows"}),
            "bound",
            force_cost::Estimator::NumberConservingShadows,
            Confidence::Bound,
        ),
        (
            json!({"kind": "fermionic_shadows"}),
            "estimate",
            force_cost::Estimator::FermionicShadows,
            Confidence::Estimate,
        ),
    ] {
        let refused = failure(&task(force(estimator, 1e-3, basis)));
        assert_eq!(refused["error_code"], "UNSUPPORTED");
        let kept = &refused["data"];
        assert!(kept["force_cost"]["report"].is_null());
        assert_eq!(kept["force_cost"]["refusal"], refused["error"]);
        assert!(kept["one_rdm"]["alpha"].is_array());
        let direct = force_cost::run(
            &ctx,
            &h2_derivatives(&[0.3, -0.7]),
            None,
            &force_cost::Options {
                epsilon: 1e-3,
                failure_probability: 0.01,
                estimator: kind,
                basis: confidence,
            },
        )
        .expect_err("refused");
        assert_eq!(refused["error"], serde_json::to_value(&direct).unwrap());
    }

    // A derivative that is not on the dump's orbitals is refused by name.
    let mut bad = force(json!({"kind": "pauli_shadows"}), 1e-3, "bound");
    bad["components"][1]["one_body"] = json!([[0.1, 0.0, 0.0], [0.0, 0.1, 0.0]]);
    let message = failure(&task(bad))["error"].to_string();
    assert!(message.contains("component 1"), "{message}");
}

/// **A matrix-product state is estimated in the dump's orbital labels,
/// whatever order its sites are in.** The same DMRG state in two site orders:
/// the energy observable — the Jordan–Wigner Hamiltonian of the dump's own
/// order — reads the full-CI energy of `qemicore_ops` from both, and the
/// natural occupations agree.
#[test]
fn a_reordered_matrix_product_state_is_estimated_in_the_dumps_orbital_labels() {
    let system = systems::hydrogen_chain(4, 1.8);
    let (exact, _) = systems::reference_ground_state(&system);
    let estimate = |ordering: Value| {
        data(
            &json!({"verb": "estimate", "hamiltonian": fermion(&dump(&system)),
            "state": {"kind": "mps", "max_bond": 16, "ordering": ordering, "seed": 6},
            "estimator": {"kind": "exact"}, "two_body": true}),
        )
    };
    let plain = estimate(Value::Null);
    let moved = estimate(json!([3, 1, 0, 2]));
    for out in [&plain, &moved] {
        assert!((number(&out["energy"]["value"]) - exact).abs() < 1e-7);
        assert!((contracted_energy(&system, out) - exact).abs() < 1e-7);
        assert!((number(&out["particles"]["value"]) - 4.0).abs() < 1e-9);
    }
    let (a, b) = (
        numbers(&plain["one_rdm"]["alpha"]),
        numbers(&moved["one_rdm"]["alpha"]),
    );
    for (x, y) in a.iter().zip(&b) {
        assert!((x - y).abs() < 1e-6, "{x} {y}");
    }
}

/// **The estimators' ceiling is refused by name before anything is built.**
#[test]
fn a_register_above_the_ceiling_is_refused_by_name() {
    let wide = systems::hubbard_sites(9, 1.0, 2.0, 1, 1);
    let refused = failure(
        &json!({"verb": "estimate", "hamiltonian": fermion(&dump(&wide)),
        "state": {"kind": "hf"}, "estimator": {"kind": "exact"}}),
    );
    assert_eq!(refused["error_code"], "UNSUPPORTED");
    let message = refused["error"].to_string();
    assert!(message.contains("MAX_SPIN_ORBITALS is 16"), "{message}");
}
