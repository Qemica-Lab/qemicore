//! The solve verb, held to exact diagonalisation done another way: every
//! method returns the ground energy within the error it reports, the
//! classical default beside it is the spectrum of `qemicore_ops`, and the
//! assumptions a request makes come back on its result.
//!
//! Two Hamiltonians: minimal-basis H2 from its dump, mapped by Jordan–Wigner,
//! and a three-site Ising chain in a tilted field given as operator text. The
//! references are the closed form of H2 and `qemicore_ops::fock::ground_state`
//! on Pauli sums built here by hand.

mod quantum_support;

use qemicore::common::ctx::Ctx;
use qemicore::ops::{Complex, PauliString, PauliSum, fock};
use qemicore::tensor::linalg;
use qemicore::workflow::quantum;
use quantum_support::{
    H2, data, failure, fermion, h2, h2_closed_form, number, numbers, request, total_hamiltonian,
};
use serde_json::{Value, json};

/// `H = -(Z0 Z1 + Z1 Z2) - 0.4 Σ X_j - 0.5 Σ Z_j + 0.25`, as Qiskit labels
/// (qubit 0 rightmost) and as a Pauli sum built from bit masks. The
/// longitudinal field breaks the symmetry between the two ferromagnetic
/// states, so the product state `|000>` is dominated by the ground state.
const CHAIN: &str = "-1.0 * IZZ\n-1.0 * ZZI\n-0.4 * IIX\n-0.4 * IXI\n-0.4 * XII\n\
                     -0.5 * IIZ\n-0.5 * IZI\n-0.5 * ZII\n0.25 * III\n";

fn chain() -> PauliSum {
    let mut h = PauliSum::new(3).unwrap();
    for z in [0b011, 0b110] {
        h.add(PauliString { x: 0, z }, Complex::real(-1.0));
    }
    for bit in [0b001, 0b010, 0b100] {
        h.add(PauliString { x: bit, z: 0 }, Complex::real(-0.4));
        h.add(PauliString { x: 0, z: bit }, Complex::real(-0.5));
    }
    h.add(PauliString::IDENTITY, Complex::real(0.25));
    h
}

fn chain_source() -> Value {
    json!({"format": "qiskit_labels", "qubits": 3, "text": CHAIN})
}

/// One problem: the request's Hamiltonian and initial state, and from
/// `qemicore_ops` the ground energy, the weight of the initial state on it,
/// and the distance to the next level the state has weight on.
struct Problem {
    name: &'static str,
    hamiltonian: Value,
    initial_state: Value,
    ground: f64,
    overlap: f64,
    gap: f64,
}

/// Every eigenpair of a real Pauli sum, by the dense solver of
/// `qemicore_tensor` on the matrix `qemicore_ops` builds.
fn spectrum(h: &PauliSum) -> (Vec<f64>, Vec<Vec<f64>>) {
    let matrix = h.to_matrix().unwrap();
    let (values, vectors) = linalg::eigh(&Ctx::new(), &matrix).unwrap();
    let dim = values.len();
    let columns = (0..dim)
        .map(|k| (0..dim).map(|r| vectors.get(r, k)).collect())
        .collect();
    (values, columns)
}

/// The lowest level `state` has weight on, that weight, and the distance to
/// the next such level.
fn place(h: &PauliSum, state: &[f64]) -> (f64, f64, f64) {
    let (values, vectors) = spectrum(h);
    let mut levels: Vec<(f64, f64)> = Vec::new();
    for (value, vector) in values.iter().zip(&vectors) {
        let inner = vector
            .iter()
            .zip(state)
            .fold(0.0, |acc, (a, b)| acc + a * b);
        match levels.last_mut() {
            Some(last) if (value - last.0).abs() < 1e-9 => last.1 += inner * inner,
            _ => levels.push((*value, inner * inner)),
        }
    }
    let supported: Vec<(f64, f64)> = levels.into_iter().filter(|l| l.1 > 1e-12).collect();
    let gap = supported
        .get(1)
        .map_or(f64::INFINITY, |next| next.0 - supported[0].0);
    (supported[0].0, supported[0].1, gap)
}

fn problems() -> Vec<Problem> {
    // H2 from the Hartree-Fock determinant: qubits 0 and 1 occupied.
    let h2_sum = total_hamiltonian(&h2());
    let mut hf = vec![0.0; 16];
    hf[0b0011] = 1.0;
    let (ground, overlap, gap) = place(&h2_sum, &hf);
    let (closed_form, doubly) = h2_closed_form();
    assert!((ground - closed_form).abs() < 1e-12);
    assert!((overlap - (1.0 - doubly)).abs() < 1e-12);
    let molecule = Problem {
        name: "H2",
        hamiltonian: fermion(H2),
        initial_state: json!({"prepared": {"kind": "hf"}}),
        ground,
        overlap,
        gap,
    };
    // The chain from the ferromagnetic product state |000>.
    let chain_sum = chain();
    let mut up = vec![0.0; 8];
    up[0] = 1.0;
    let (ground, overlap, gap) = place(&chain_sum, &up);
    let (lowest, _) = fock::ground_state(&Ctx::new(), &chain_sum).unwrap();
    assert!(
        (ground - lowest).abs() < 1e-10,
        "the state misses the ground level"
    );
    let spins = Problem {
        name: "chain",
        hamiltonian: chain_source(),
        initial_state: json!({"basis": "000"}),
        ground,
        overlap,
        gap,
    };
    vec![molecule, spins]
}

fn task(problem: &Problem, method: &Value, rest: &Value) -> Value {
    let mut task = json!({"verb": "solve", "hamiltonian": problem.hamiltonian,
        "initial_state": problem.initial_state, "method": method});
    for (key, value) in rest.as_object().expect("an object") {
        task[key] = value.clone();
    }
    task
}

/// What every result must say whatever the method: the classical default is
/// exact diagonalisation, and the state's weight on the ground level is the
/// weight `qemicore_ops` finds.
fn check_classical(problem: &Problem, out: &Value) {
    let classical = &out["classical"];
    assert!((number(&classical["ground_energy"]) - problem.ground).abs() < 1e-9);
    assert!((number(&classical["lowest_eigenvalue"]) - problem.ground).abs() < 1e-9);
    assert!((number(&classical["overlap"]) - problem.overlap).abs() < 1e-9);
    assert_eq!(out["assumptions"]["checked"], false);
}

/// **With exact signals every method returns the ground energy within the
/// error it states**, on both Hamiltonians, and the classical default beside
/// it is exact diagonalisation. `sampling: analytic`, `unitary: exact`: the
/// algorithm apart from shot noise and product-formula error.
#[test]
fn every_method_returns_the_ground_energy_with_exact_signals() {
    for problem in problems() {
        let eta = 0.9 * problem.overlap;
        let gap = 0.9 * problem.gap;
        let prior = json!({"energy": problem.ground + 0.004, "radius": 0.01});
        let cases = [
            (
                json!({"kind": "krylov", "dimension": 6, "step": 0.6}),
                json!({}),
                1e-7,
            ),
            (
                json!({"kind": "krylov", "basis": "chebyshev", "dimension": 6}),
                json!({}),
                1e-7,
            ),
            (
                json!({"kind": "statistical_phase_estimation", "precision": 0.01}),
                json!({"assumptions": {"overlap": eta}}),
                0.01,
            ),
            (
                json!({"kind": "gaussian_filter", "precision": 0.01}),
                json!({"assumptions": {"overlap": eta, "gap": gap, "prior": prior}}),
                0.01,
            ),
            (
                json!({"kind": "robust_phase_estimation", "precision": 1e-3}),
                json!({"assumptions": {"overlap": eta}}),
                1e-3,
            ),
        ];
        for (method, rest, tolerance) in cases {
            let out = data(&task(&problem, &method, &rest));
            let label = format!("{} {}", problem.name, method["kind"]);
            let solution = &out["solution"];
            let energy = number(&solution["energy"]);
            assert!(
                (energy - problem.ground).abs() <= tolerance,
                "{label}: {energy} against {}",
                problem.ground
            );
            // Where the method states an error, the energy is within it.
            if let Some(error) = solution["error"].as_f64() {
                assert!(
                    error <= tolerance * (1.0 + 1e-12),
                    "{label}: states {error}"
                );
                assert!((energy - problem.ground).abs() <= error, "{label}");
            } else {
                assert_eq!(solution["assurance"], "heuristic", "{label}");
            }
            check_classical(&problem, &out);
            // An analytic run of a method with a bound is also its design:
            // what the guaranteed run would cost is on the result.
            if solution["error"].is_number() {
                let time = number(&out["detail"]["guaranteed_total_evolution_time"]);
                assert!(
                    time > number(&solution["cost"]["max_evolution_time"]),
                    "{label}"
                );
            }
            // Exact signals cost no repetitions, and no formula was used.
            assert_eq!(solution["cost"]["repetitions"], 0, "{label}");
            assert!(
                solution["cost"]["max_depth"].as_u64().unwrap() >= 1,
                "{label}"
            );
            assert!(solution["trotter"].is_null(), "{label}");
            // The assumptions the request made are the ones repeated.
            let asked = rest
                .get("assumptions")
                .cloned()
                .unwrap_or_else(|| json!({}));
            for key in ["overlap", "gap", "prior"] {
                let expected = asked.get(key).cloned().unwrap_or(Value::Null);
                assert_eq!(out["assumptions"][key], expected, "{label} {key}");
            }
            match asked.get("overlap") {
                Some(floor) => {
                    assert_eq!(solution["overlap"]["kind"], "at_least", "{label}");
                    assert_eq!(&solution["overlap"]["value"], floor, "{label}");
                }
                None => assert_eq!(solution["overlap"]["kind"], "nonzero", "{label}"),
            }
            assert_eq!(out["detail"]["method"], method["kind"], "{label}");
            assert!(
                (number(&out["mean_energy"]) - problem.ground) >= -1e-12,
                "{label}: the mean energy is variational"
            );
        }
    }
}

/// **With sampled signals the energy is within the stated error, at fixed
/// seeds**, and the result accounts for what it spent. The three methods
/// with a finite-sample bound draw the count their bound asks for and state
/// the failure probability; the two subspace methods state a first-order
/// shot-noise estimate, and are held to six of them.
#[test]
fn sampled_runs_stay_within_the_error_they_state() {
    for problem in problems() {
        let eta = 0.9 * problem.overlap;
        let gap = 0.9 * problem.gap;
        let prior = json!({"energy": problem.ground - 0.003, "radius": 0.01});
        for (method, assumptions) in [
            (
                json!({"kind": "statistical_phase_estimation", "precision": 0.02,
                       "failure_probability": 0.01}),
                json!({"overlap": eta}),
            ),
            (
                json!({"kind": "gaussian_filter", "precision": 0.02}),
                json!({"overlap": eta, "gap": gap, "prior": prior}),
            ),
            (
                json!({"kind": "robust_phase_estimation", "precision": 0.005}),
                json!({"overlap": eta}),
            ),
        ] {
            let out = data(&task(
                &problem,
                &method,
                &json!({"sampling": "guaranteed", "seed": 17, "assumptions": assumptions}),
            ));
            let label = format!("{} {}", problem.name, method["kind"]);
            let solution = &out["solution"];
            let error = number(&solution["error"]);
            assert!(
                error <= number(&method["precision"]) * (1.0 + 1e-12),
                "{label}"
            );
            assert!(
                (number(&solution["energy"]) - problem.ground).abs() <= error,
                "{label}: {} against {}",
                solution["energy"],
                problem.ground
            );
            assert_eq!(solution["assurance"], "bound", "{label}");
            assert!(
                number(&solution["failure_probability"]) <= 0.01 + 1e-15,
                "{label}"
            );
            let cost = &solution["cost"];
            assert!(cost["repetitions"].as_u64().unwrap() > 0, "{label}");
            assert!(number(&cost["total_evolution_time"]) > 0.0, "{label}");
            assert!(
                number(&cost["total_evolution_time"]) >= number(&cost["max_evolution_time"]),
                "{label}"
            );
            check_classical(&problem, &out);
        }
        for method in [
            json!({"kind": "krylov", "dimension": 3, "step": 0.6, "threshold": 1e-2}),
            json!({"kind": "subspace_expansion", "threshold": 1e-2}),
        ] {
            let out = data(&task(
                &problem,
                &method,
                &json!({"sampling": {"fixed": 200_000}, "seed": 23}),
            ));
            let label = format!("{} {}", problem.name, method["kind"]);
            let solution = &out["solution"];
            let stated = number(&solution["error"]);
            assert!(stated > 0.0, "{label}");
            assert_eq!(solution["assurance"], "estimate", "{label}");
            assert!(
                solution["cost"]["repetitions"].as_u64().unwrap() > 0,
                "{label}"
            );
            // The stated error covers shot noise only; the analytic run of
            // the same subspace says where the noise is centred.
            let analytic = data(&task(&problem, &method, &json!({})));
            let centre = number(&analytic["solution"]["energy"]);
            assert!(
                (number(&solution["energy"]) - centre).abs() <= 6.0 * stated,
                "{label}: {} against {centre} with {stated}",
                solution["energy"]
            );
            assert!(
                centre >= problem.ground - 1e-9,
                "{label}: a Ritz value is variational"
            );
        }
    }
}

/// **A product formula's error is an entry of its own**, measured against
/// exact evolution, and the energy is within the stated error plus that
/// entry.
#[test]
fn a_product_formula_reports_its_error_apart_from_the_energy() {
    for problem in problems() {
        let out = data(&task(
            &problem,
            &json!({"kind": "robust_phase_estimation", "precision": 2e-3}),
            &json!({"unitary": {"kind": "trotter", "order": 2, "steps": 4},
                   "assumptions": {"overlap": 0.9 * problem.overlap}}),
        ));
        let solution = &out["solution"];
        assert_eq!(out["unitary"], "trotter");
        let term = &solution["trotter"];
        let (distance, bound) = (
            number(&term["unitary_distance"]),
            number(&term["energy_bound"]),
        );
        assert!(distance > 0.0 && bound > 0.0, "{}: {term}", problem.name);
        let miss = (number(&solution["energy"]) - problem.ground).abs();
        assert!(
            miss <= number(&solution["error"]) + bound,
            "{}: {miss}",
            problem.name
        );
        // A statement that rests on the formula's spectrum is an estimate.
        assert_eq!(solution["assurance"], "estimate");

        // A Krylov basis built from the formula still projects H itself.
        let krylov = data(&task(
            &problem,
            &json!({"kind": "krylov", "dimension": 6, "step": 0.6}),
            &json!({"unitary": {"kind": "trotter", "steps": 2}}),
        ));
        assert!(krylov["solution"]["trotter"]["unitary_distance"].is_number());
        assert_eq!(krylov["detail"]["toeplitz_hamiltonian"], false);
        let energy = number(&krylov["solution"]["energy"]);
        assert!(
            energy >= problem.ground - 1e-8 && energy - problem.ground < 1e-4,
            "{}: {energy} against {}",
            problem.name,
            problem.ground
        );
    }
}

/// **Krylov recovers the ground energy where textbook phase estimation
/// would almost never succeed.** From the doubly excited determinant of H2
/// the weight on the ground state is the closed-form `c2^2`, about 1.3 %:
/// that is the success probability the classical default reports, the one
/// the prepare verb reports for the same specification, and the Krylov
/// subspace of two vectors still holds the ground state exactly.
#[test]
fn krylov_recovers_the_ground_energy_from_a_state_of_low_overlap() {
    let (ground, doubly) = h2_closed_form();
    assert!(doubly < 0.02);
    let state = json!({"kind": "determinants", "terms": [{"bits": "0011", "coefficient": 1.0}]});
    let out = data(&json!({"verb": "solve", "hamiltonian": fermion(H2),
        "initial_state": {"prepared": state},
        "method": {"kind": "krylov", "dimension": 2, "step": 0.7}}));
    assert!((number(&out["solution"]["energy"]) - ground).abs() < 1e-8);
    assert_eq!(out["solution"]["overlap"]["kind"], "nonzero");
    assert!((number(&out["classical"]["overlap"]) - doubly).abs() < 1e-10);
    assert!((number(&out["classical"]["ground_energy"]) - ground).abs() < 1e-10);
    assert_eq!(out["initial_state"], "prepared");
    assert_eq!(out["state"]["kind"], "determinants");
    // Far from the ground energy on average: the state is the excited one.
    assert!(number(&out["mean_energy"]) > ground + 1.0);

    let prepared = data(
        &json!({"verb": "prepare", "hamiltonian": fermion(H2), "state": state,
        "overlap": {}}),
    );
    let qpe = &prepared["state"]["overlap"]["qpe"];
    assert!((number(&qpe["success_probability"]) - doubly).abs() < 1e-10);
    assert!((number(&qpe["expected_repetitions"]) - 1.0 / doubly).abs() < 1e-6);
    assert!(number(&qpe["repetitions_for_confidence"]) > 200.0);

    // Robust phase estimation needs a dominant level and says so by name.
    let refused = failure(&json!({"verb": "solve", "hamiltonian": fermion(H2),
        "initial_state": {"prepared": state},
        "method": {"kind": "robust_phase_estimation", "precision": 1e-3},
        "assumptions": {"overlap": doubly}}));
    assert!(
        refused["error"].to_string().contains("0.5359"),
        "{}",
        refused["error"]
    );
}

/// **A subspace expansion returns the excited states its pool reaches, and
/// each is an eigenvalue.** On the exact ground state of H2 the
/// spin-conserving singles reach the ground state and the two open-shell
/// levels; the doubles add the doubly excited singlet. Every Ritz value is
/// compared with the spectrum of `qemicore_ops`.
#[test]
fn a_subspace_expansion_returns_eigenvalues_for_the_states_its_pool_reaches() {
    let (values, _) = spectrum(&total_hamiltonian(&h2()));
    let (ground, _) = h2_closed_form();
    let run = |pool: Value| {
        data(&json!({"verb": "solve", "hamiltonian": fermion(H2),
            "initial_state": {"prepared": {"kind": "ci", "source": {"kind": "casci"}}},
            "method": {"kind": "subspace_expansion", "pool": pool}}))
    };
    let singles = run(json!({}));
    let doubles = run(json!({"doubles": true}));
    for out in [&singles, &doubles] {
        let energies = numbers(&out["detail"]["energies"]);
        assert!((energies[0] - ground).abs() < 1e-9);
        assert!((number(&out["solution"]["energy"]) - ground).abs() < 1e-9);
        for energy in &energies {
            assert!(
                values.iter().any(|v| (v - energy).abs() < 1e-8),
                "{energy} is not an eigenvalue"
            );
        }
        let excitations = numbers(&out["detail"]["excitation_energies"]);
        assert!(excitations[0].abs() < 1e-12);
        for (energy, excitation) in energies.iter().zip(&excitations) {
            assert!((energy - energies[0] - excitation).abs() < 1e-12);
        }
        assert!(out["unitary"].is_null());
        // The identity leads the pool, and the threshold's work is reported.
        assert_eq!(
            out["detail"]["pool"][0],
            json!({"creators": [], "annihilators": []})
        );
        let regularisation = &out["detail"]["regularisation"];
        assert_eq!(
            regularisation["kept"].as_u64().unwrap()
                + regularisation["dropped"].as_array().unwrap().len() as u64,
            out["detail"]["pool"].as_array().unwrap().len() as u64
        );
        assert!(!regularisation["ladder"].as_array().unwrap().is_empty());
    }
    assert!(
        numbers(&doubles["detail"]["energies"]).len()
            > numbers(&singles["detail"]["energies"]).len()
    );
}

/// **A basis state and amplitudes are initial states too, on either kind of
/// Hamiltonian, and the wrong width is refused.**
#[test]
fn plain_initial_states_are_read_on_the_register_of_the_hamiltonian() {
    let (ground, _) = h2_closed_form();
    let solve = |hamiltonian: Value, initial_state: Value| {
        json!({"verb": "solve", "hamiltonian": hamiltonian, "initial_state": initial_state,
            "method": {"kind": "krylov", "dimension": 3, "step": 0.7}})
    };
    // Character j is qubit j: the Hartree-Fock determinant of H2.
    let out = data(&solve(fermion(H2), json!({"basis": "1100"})));
    assert!((number(&out["solution"]["energy"]) - ground).abs() < 1e-8);
    assert_eq!(out["initial_state"], "basis");
    assert!(out["state"].is_null());
    let mut amplitudes = vec![0.0; 16];
    amplitudes[0b0011] = 0.6;
    amplitudes[0b1100] = 0.8;
    let out = data(&solve(fermion(H2), json!({"amplitudes": amplitudes})));
    assert!((number(&out["solution"]["energy"]) - ground).abs() < 1e-8);
    assert_eq!(out["initial_state"], "amplitudes");

    for bad in [json!({"basis": "110"}), json!({"amplitudes": [1.0, 0.0]})] {
        let refused = failure(&solve(fermion(H2), bad));
        assert_eq!(refused["error_code"], "INVALID_INPUT");
    }
    // A state specification needs a fermionic Hamiltonian: refused before
    // the request has an identity.
    let error = quantum::execute_json(
        &Ctx::new(),
        &request(&solve(chain_source(), json!({"prepared": {"kind": "hf"}}))),
    )
    .expect_err("an operator text has no orbitals");
    assert!(error.to_string().contains("FCIDUMP"), "{error}");
}

/// **A sample-based diagonalisation is reachable from a solve request**, with
/// its samples drawn from the initial state or supplied as counts. On
/// minimal-basis H2 both closed-shell determinants span, with spin
/// symmetrisation, the whole sector, so any sample holding both is the
/// closed-form ground energy; a sample of the Hartree–Fock determinant alone
/// is the Hartree–Fock energy `2h11 + J11` and nothing lower.
#[test]
fn sample_based_diagonalisation_is_reachable_from_a_solve_request() {
    use quantum_support::{CORE, H11, J11};
    let (ground, _) = h2_closed_form();
    let ci = json!({"prepared": {"kind": "ci", "source": {"kind": "casci"}}});
    let sampled = data(&json!({"verb": "solve", "hamiltonian": fermion(H2),
        "initial_state": ci, "sampling": {"fixed": 200}, "seed": 3,
        "method": {"kind": "sample_based_diagonalisation"}}));
    assert!((number(&sampled["solution"]["energy"]) - ground).abs() < 1e-9);
    assert_eq!(sampled["solution"]["assurance"], "heuristic");
    assert!(sampled["solution"]["error"].is_null());
    assert_eq!(sampled["solution"]["cost"]["repetitions"], 200);
    assert!(sampled["unitary"].is_null());
    let detail = &sampled["detail"];
    assert_eq!(detail["method"], "sample_based_diagonalisation");
    assert_eq!(detail["source"], "state");
    assert_eq!(detail["shots"], 200);
    assert_eq!(detail["spin_symmetrise"], true);
    assert_eq!(detail["sector_dimension"], 4);
    assert_eq!(detail["rounds"].as_array().unwrap().len(), 3);
    assert_eq!(detail["leading"][0]["bits"], "1100");
    check_classical_ground(&sampled, ground);

    // Supplied counts, one of them a lost electron that recovery repairs.
    let counted = data(&json!({"verb": "solve", "hamiltonian": fermion(H2),
        "initial_state": {"basis": "1100"},
        "method": {"kind": "sqd", "counts": [
            {"bits": "1100", "count": 90}, {"bits": "0011", "count": 10},
            {"bits": "1000", "count": 5}]}}));
    assert!((number(&counted["solution"]["energy"]) - ground).abs() < 1e-9);
    let rounds = counted["detail"]["rounds"].as_array().unwrap();
    assert_eq!(counted["detail"]["source"], "counts");
    assert_eq!(rounds[0]["valid_shots"], 100);
    assert_eq!(rounds[0]["recovered_shots"], 0);
    assert_eq!(rounds[1]["recovered_shots"], 5);

    // Hartree–Fock alone: one determinant, the Hartree–Fock energy.
    let hf = data(&json!({"verb": "solve", "hamiltonian": fermion(H2),
        "initial_state": {"basis": "1100"},
        "method": {"kind": "sample_based_diagonalisation", "iterations": 1,
                   "counts": [{"bits": "1100", "count": 7}]}}));
    assert!((number(&hf["solution"]["energy"]) - (2.0 * H11 + J11 + CORE)).abs() < 1e-12);
    assert_eq!(hf["detail"]["dimension"], 1);

    // Refusals: no samples, two sources of samples, a unitary, a qubit
    // operator, the wrong width, a repeated outcome.
    // A refusal in resolution comes back before the request has an
    // identity; one in execution as a failed result. Either names its field.
    let refused = |task: Value| -> String {
        match quantum::execute_json(&Ctx::new(), &request(&task)) {
            Err(error) => serde_json::to_value(&error).unwrap()["field"]
                .as_str()
                .unwrap_or_default()
                .to_owned(),
            Ok(_) => failure(&task)["error"]["field"]
                .as_str()
                .unwrap_or_default()
                .to_owned(),
        }
    };
    let base = |method: Value, rest: Value| {
        let mut task = json!({"verb": "solve", "hamiltonian": fermion(H2),
            "initial_state": {"basis": "1100"}, "method": method});
        for (k, v) in rest.as_object().unwrap() {
            task[k] = v.clone();
        }
        task
    };
    let sqd = json!({"kind": "sample_based_diagonalisation"});
    let with_counts = |counts: Value| json!({"kind": "sqd", "counts": counts});
    assert_eq!(
        refused(base(sqd.clone(), json!({}))),
        "quantum.solve.sampling"
    );
    assert_eq!(
        refused(base(
            with_counts(json!([{"bits": "1100", "count": 1}])),
            json!({"sampling": {"fixed": 5}})
        )),
        "quantum.solve.sampling"
    );
    assert_eq!(
        refused(base(
            sqd.clone(),
            json!({"sampling": {"fixed": 5}, "unitary": {"kind": "exact"}})
        )),
        "quantum.solve.unitary"
    );
    assert_eq!(
        refused(json!({"verb": "solve", "hamiltonian": chain_source(),
            "initial_state": {"basis": "000"}, "sampling": {"fixed": 5}, "method": sqd})),
        "quantum.solve.hamiltonian"
    );
    assert_eq!(
        refused(base(
            with_counts(json!([{"bits": "110", "count": 1}])),
            json!({})
        )),
        "quantum.solve.method.counts[0]"
    );
    assert_eq!(
        refused(base(
            with_counts(json!([{"bits": "1100", "count": 1}, {"bits": "1100", "count": 2}])),
            json!({})
        )),
        "quantum.solve.method.counts"
    );
}

/// The classical default beside a result is the closed-form ground energy.
fn check_classical_ground(out: &Value, ground: f64) {
    let classical = &out["classical"];
    assert!((number(&classical["ground_energy"]) - ground).abs() < 1e-9);
    assert_eq!(classical["dimension"], 16);
}

/// **Above the statevector ceiling, supplied counts run on the dump alone.**
/// An eleven-site Hubbard chain with one electron of each spin is 22 qubits,
/// past the 20 a state is held for. At `U = 0` its ground energy is twice the
/// lowest hopping level, `−4 t cos(π/12)`. Counts holding every determinant
/// of the sector reproduce it; the mean energy of the initial basis state is
/// read off the diagonal strings (zero: no on-site term); there is no state
/// and no classical default.
#[test]
fn supplied_counts_run_above_the_statevector_ceiling() {
    let n = 11;
    let chain = quantum_support::systems::hubbard_sites(n, 1.0, 0.0, 1, 1);
    let mut counts = Vec::new();
    for a in 0..n {
        for b in 0..n {
            let mut bits = vec!['0'; 2 * n];
            bits[2 * a] = '1';
            bits[2 * b + 1] = '1';
            counts.push(json!({"bits": bits.iter().collect::<String>(), "count": 1 + (a + b) % 3}));
        }
    }
    let mut basis = "11".to_owned();
    basis.push_str(&"0".repeat(2 * n - 2));
    let out = data(&json!({"verb": "solve",
        "hamiltonian": fermion(&quantum_support::dump(&chain)),
        "initial_state": {"basis": basis},
        "method": {"kind": "sqd", "iterations": 1, "batches": 1,
                   "samples_per_batch": 500, "counts": counts}}));
    let exact = -4.0 * (std::f64::consts::PI / 12.0).cos();
    assert!(
        (number(&out["solution"]["energy"]) - exact).abs() < 1e-9,
        "{} against {exact}",
        out["solution"]["energy"]
    );
    assert_eq!(out["qubits"], 22);
    assert_eq!(out["detail"]["dimension"], 121);
    assert!(number(&out["mean_energy"]).abs() < 1e-12);
    assert!(out["classical"].is_null());
    assert!(out["state"].is_null());
    // Above the ceiling the initial state must be a basis state.
    let refused = quantum::execute_json(
        &Ctx::new(),
        &request(&json!({"verb": "solve",
            "hamiltonian": fermion(&quantum_support::dump(&chain)),
            "initial_state": {"prepared": {"kind": "hf"}},
            "method": {"kind": "sqd", "counts": [{"bits": "1".repeat(2) + &"0".repeat(20),
                                                  "count": 1}]}})),
    )
    .expect("an identity");
    assert_ne!(refused.exit_code, 0);
}

/// **QCELS returns the ground energy of H2 from its Hartree–Fock
/// determinant, under the label each run earns.** On the exact signal at the
/// proven depth constant it is a bound within the precision asked; with a
/// smaller depth constant or a fixed number of shots a heuristic with no
/// error stated; with a product formula an estimate. The result carries the
/// design and every level, and the long name is an alias.
#[test]
fn qcels_returns_the_ground_energy_under_the_label_each_run_earns() {
    let problem = problems().remove(0);
    assert_eq!(problem.name, "H2");
    let eta = 0.9 * problem.overlap;
    let floor = json!({"assumptions": {"overlap": eta}});

    // QCELS, exact signal: the proven design, a bound.
    let qcels = json!({"kind": "qcels", "precision": 1e-3});
    let out = data(&task(&problem, &qcels, &floor));
    let solution = &out["solution"];
    let energy = number(&solution["energy"]);
    assert!(
        solution["method"]
            .as_str()
            .is_some_and(|name| name.contains("complex exponential least squares")),
        "{}",
        solution["method"]
    );
    assert_eq!(solution["assurance"], "bound");
    let error = number(&solution["error"]);
    assert!(error <= 1e-3 * (1.0 + 1e-12), "states {error}");
    assert!((energy - problem.ground).abs() <= error, "{energy}");
    assert_eq!(solution["overlap"]["kind"], "at_least");
    assert_eq!(solution["cost"]["repetitions"], 0);
    let detail = &out["detail"];
    assert_eq!(detail["method"], "qcels");
    assert_eq!(detail["proven"], true);
    assert_eq!(detail["points"], 5, "the default of the estimator");
    assert_eq!(
        number(&detail["depth_constant"]).to_bits(),
        number(&detail["proven_depth_constant"]).to_bits()
    );
    assert!(detail["shot_noise_ratio"].is_null());
    let levels = detail["levels"].as_array().expect("levels");
    assert!(levels.len() >= 2);
    let last = levels.last().expect("a level");
    assert!((number(&last["energy"]) - energy).abs() < 1e-12);
    assert!(number(&last["amplitude"]) > 0.71, "the dominant level");
    check_classical(&problem, &out);
    eprintln!(
        "H2 qcels: {energy:.10} against {:.10}; depth constant {}, {} levels",
        problem.ground,
        detail["depth_constant"],
        levels.len()
    );
    // The long name is the same method.
    let long = data(&task(
        &problem,
        &json!({"kind": "quantum_complex_exponential_least_squares", "precision": 1e-3}),
        &floor,
    ));
    assert_eq!(long["solution"]["energy"], solution["energy"]);
    assert_eq!(long["detail"]["method"], "qcels");

    // A depth constant below the proven one runs, and says heuristic.
    let shallow = data(&task(
        &problem,
        &json!({"kind": "qcels", "precision": 1e-3, "depth_constant": 0.2, "points": 8}),
        &floor,
    ));
    assert_eq!(shallow["solution"]["assurance"], "heuristic");
    assert!(shallow["solution"]["error"].is_null());
    assert_eq!(shallow["detail"]["proven"], false);
    assert_eq!(shallow["detail"]["points"], 8);

    // A product formula: an estimate, its error an entry of its own.
    let formula = data(&task(
        &problem,
        &qcels,
        &json!({"assumptions": {"overlap": eta},
                "unitary": {"kind": "trotter", "order": 2, "steps": 4}}),
    ));
    assert_eq!(formula["solution"]["assurance"], "estimate");
    assert!(formula["solution"]["trotter"]["unitary_distance"].is_number());

    // A fixed number of shots: heuristic, no error stated, what was spent
    // accounted for.
    let sampled = data(&task(
        &problem,
        &json!({"kind": "qcels", "precision": 0.01}),
        &json!({"assumptions": {"overlap": eta}, "sampling": {"fixed": 4000}, "seed": 11}),
    ));
    let solution = &sampled["solution"];
    assert_eq!(solution["assurance"], "heuristic");
    assert!(solution["error"].is_null());
    assert!(solution["cost"]["repetitions"].as_u64().unwrap() > 0);
    assert_eq!(sampled["detail"]["shots"], 4000);
    let ratio = number(&sampled["detail"]["shot_noise_ratio"]);
    assert!(ratio > 0.0 && ratio <= 1.0, "{ratio}");
    let sampled_energy = number(&solution["energy"]);
    eprintln!(
        "H2 qcels, 4000 shots: {sampled_energy:.6} against {:.6} (ratio {ratio:.3})",
        problem.ground
    );
    assert!((sampled_energy - problem.ground).abs() < 0.05);
}

/// **ODMD returns the ground energy of H2 as a heuristic with its
/// diagnostics**, from the complex signal and from its real part, reading no
/// assumption; the long name is an alias, and a sampled run records its
/// shots and the noise level its threshold rule assumed.
#[test]
fn odmd_returns_the_ground_energy_as_a_heuristic_with_diagnostics() {
    let problem = problems().remove(0);
    assert_eq!(problem.name, "H2");
    for signal in ["complex", "real"] {
        let out = data(&task(
            &problem,
            &json!({"kind": "odmd", "snapshots": 16, "signal": signal}),
            &json!({}),
        ));
        let solution = &out["solution"];
        let energy = number(&solution["energy"]);
        assert!(
            solution["method"]
                .as_str()
                .is_some_and(|name| name.contains("dynamic mode decomposition")),
            "{}",
            solution["method"]
        );
        assert_eq!(solution["assurance"], "heuristic", "{signal}");
        assert!(solution["error"].is_null(), "{signal}");
        assert_eq!(solution["overlap"]["kind"], "nonzero");
        assert!(
            (energy - problem.ground).abs() < 1e-6,
            "{signal}: {energy} against {}",
            problem.ground
        );
        let detail = &out["detail"];
        assert_eq!(detail["method"], "odmd");
        assert_eq!(detail["signal"], signal);
        assert_eq!(detail["snapshots"], 16);
        assert_eq!(detail["delays"], 8, "the default embedding of one half");
        assert!(number(&detail["time_step"]) < number(&detail["time_step_limit"]));
        assert!(detail["rank"].as_u64().unwrap() >= 1);
        assert!((number(&detail["modulus"]) - 1.0).abs() < 1e-6, "{signal}");
        assert!(number(&detail["residual"]) < 1e-6, "{signal}");
        assert!(!detail["trace"].as_array().expect("trace").is_empty());
        assert!(!detail["modes"].as_array().expect("modes").is_empty());
        assert_eq!(out["assumptions"]["overlap"], Value::Null);
        check_classical(&problem, &out);
        eprintln!("H2 odmd ({signal}): {energy:.10}, rank {}", detail["rank"]);
    }
    let long = data(&task(
        &problem,
        &json!({"kind": "observable_dynamic_mode_decomposition", "snapshots": 16}),
        &json!({}),
    ));
    assert_eq!(long["detail"]["method"], "odmd");
    let sampled = data(&task(
        &problem,
        &json!({"kind": "odmd", "snapshots": 16}),
        &json!({"sampling": {"fixed": 20000}, "seed": 5}),
    ));
    assert_eq!(sampled["solution"]["assurance"], "heuristic");
    assert_eq!(sampled["detail"]["shots"], 20000);
    assert!(sampled["detail"]["noise_level"].is_number());
    let sampled_energy = number(&sampled["solution"]["energy"]);
    eprintln!(
        "H2 odmd, 20000 shots: {sampled_energy:.6} against {:.6}",
        problem.ground
    );
    assert!((sampled_energy - problem.ground).abs() < 0.05);
}

/// **A guaranteed shot count is refused for QCELS and ODMD**, as
/// unsupported and before an identity exists: their published sample
/// conditions carry no constants, and the request is not run at some other
/// count. ODMD given an overlap it does not read is refused too.
#[test]
fn qcels_and_odmd_refuse_a_guaranteed_shot_count() {
    use qemicore::common::QError;
    let problem = problems().remove(0);
    let eta = 0.9 * problem.overlap;
    for (method, rest) in [
        (
            json!({"kind": "qcels", "precision": 0.01}),
            json!({"sampling": "guaranteed", "assumptions": {"overlap": eta}}),
        ),
        (
            json!({"kind": "odmd", "snapshots": 16}),
            json!({"sampling": "guaranteed"}),
        ),
    ] {
        let error = quantum::execute_json(&Ctx::new(), &request(&task(&problem, &method, &rest)))
            .expect_err("refused before an identity");
        assert!(
            matches!(&error, QError::Unsupported { what, .. } if what.contains("guaranteed")),
            "{method}: {error}"
        );
    }
    let error = quantum::execute_json(
        &Ctx::new(),
        &request(&task(
            &problem,
            &json!({"kind": "odmd", "snapshots": 16}),
            &json!({"assumptions": {"overlap": eta}}),
        )),
    )
    .expect_err("an assumption that is not read");
    assert!(
        matches!(&error, QError::InvalidInput { field, .. } if field.ends_with("solve.assumptions.overlap")),
        "{error}"
    );
}
