//! Unit tests of the prepare, estimate and solve documents: what is refused
//! before a request has an identity, what fails with one, and that every
//! ceiling a refusal names is the constant of the crate that enforces it.
//!
//! The numerical tests of these verbs — states against simulated circuits,
//! matrices against the classical density, solvers against exact
//! diagonalisation — are in the workspace test crate
//! (`tests/tests/quantum_{prepare,estimate,solve,state_documents}.rs`).

use std::fmt::Write as _;

use super::*;

const H2: &str = include_str!("../../../qemicore-interop/tests/fixtures/h2_sto3g.fcidump");

fn request(task: &Value) -> String {
    json!({"schema": REQUEST_SCHEMA, "task": task}).to_string()
}

fn run(task: &Value) -> Response {
    execute(&Ctx::new(), &parse(&request(task)).expect("parses")).expect("has an identity")
}

/// The error of a request that is refused before it has an identity.
fn refused(task: &Value) -> QError {
    match parse(&request(task)).and_then(|r| execute(&Ctx::new(), &r)) {
        Ok(response) => panic!("accepted: {response:?}"),
        Err(error) => error,
    }
}

/// The error of a request that fails with its identity intact.
fn failed(task: &Value) -> QError {
    let response = run(task);
    assert_eq!(response.status, Status::Fail);
    assert_eq!(response.content_hash.len(), 64);
    let error = response.error.expect("an error");
    assert_eq!(response.error_code, Some(error.code()));
    error
}

fn h2() -> Value {
    json!({"format": "fcidump", "text": H2})
}

/// A dump of `orbitals` orbitals whose only integrals are a diagonal
/// one-body term: enough to have a register of a given width.
fn wide(orbitals: usize, electrons: usize) -> Value {
    let mut text = format!(" &FCI NORB={orbitals},NELEC={electrons},MS2=0,\n  ISYM=1,\n &END\n");
    for p in 1..=orbitals {
        #[allow(clippy::cast_precision_loss, reason = "a small loop index")]
        let energy = -1.0 + 0.1 * p as f64;
        let _ = writeln!(text, " {energy:.3} {p} {p} 0 0");
    }
    text.push_str(" 0.0 0 0 0 0\n");
    json!({"format": "fcidump", "text": text})
}

fn prepare_task(state: &Value) -> Value {
    json!({"verb": "prepare", "hamiltonian": h2(), "state": state})
}

fn estimate_task(estimator: &Value) -> Value {
    json!({"verb": "estimate", "hamiltonian": h2(), "state": {"kind": "hf"},
        "estimator": estimator})
}

fn solve_task(method: &Value) -> Value {
    json!({"verb": "solve", "hamiltonian": h2(), "initial_state": {"basis": "1100"},
        "method": method})
}

#[test]
fn every_unknown_kind_is_refused_with_the_names_it_could_have_used() {
    let cases = [
        (prepare_task(&json!({"kind": "cc"})), "`hf`"),
        (
            prepare_task(&json!({"kind": "ci", "source": {"kind": "fci"}})),
            "`casci`",
        ),
        (
            estimate_task(&json!({"kind": "tomography"})),
            "`grouped_pauli`",
        ),
        (
            estimate_task(&json!({"kind": "grouped_pauli", "shots": 10, "commutation": "none"})),
            "`qwc`",
        ),
        (
            estimate_task(&json!({"kind": "grouped_pauli", "shots": 10, "allocation": "greedy"})),
            "`weight_proportional`",
        ),
        (solve_task(&json!({"kind": "vqe"})), "`krylov`"),
        (
            solve_task(&json!({"kind": "krylov", "basis": "lanczos", "dimension": 2})),
            "`chebyshev`",
        ),
        (
            {
                let mut task = solve_task(&json!({"kind": "krylov", "dimension": 2, "step": 1.0}));
                task["unitary"] = json!({"kind": "qsp"});
                task
            },
            "`trotter`",
        ),
        (
            {
                let mut task = solve_task(&json!({"kind": "krylov", "dimension": 2, "step": 1.0}));
                task["sampling"] = json!("adaptive");
                task
            },
            "`guaranteed`",
        ),
        (
            {
                let mut task = estimate_task(&json!({"kind": "exact"}));
                task["force_cost"] = json!({"components": [], "epsilon": 1e-3, "delta": 0.1,
                    "estimator": {"kind": "derandomized"}});
                task
            },
            "`number_conserving_shadows`",
        ),
        (
            json!({"verb": "optimize", "hamiltonian": h2()}),
            "`prepare`",
        ),
    ];
    for (task, part) in cases {
        let message = refused(&task).to_string();
        assert!(message.contains(part), "{task}: {message}");
        assert!(message.contains("unknown variant"), "{message}");
    }
    // A field that belongs to another kind of state is an unknown field.
    for task in [
        prepare_task(&json!({"kind": "hf", "max_bond": 4})),
        prepare_task(&json!({"kind": "mps", "max_determinants": 4})),
        prepare_task(&json!({"kind": "ci", "source": {"kind": "casci", "epsilon1": 0.1}})),
        solve_task(&json!({"kind": "krylov", "dimension": 2, "step": 1.0, "precision": 0.1})),
        estimate_task(&json!({"kind": "exact", "shots": 5})),
    ] {
        let message = refused(&task).to_string();
        assert!(message.contains("unknown field"), "{task}: {message}");
    }
    // What a kind requires and the request leaves out is named.
    let message = refused(&prepare_task(&json!({"kind": "ci"}))).to_string();
    assert!(message.contains("missing field `source`"), "{message}");
    let message = refused(&estimate_task(&json!({"kind": "grouped_pauli"}))).to_string();
    assert!(message.contains("missing field `shots`"), "{message}");
}

#[test]
fn fields_that_name_no_calculation_are_refused_before_an_identity() {
    let operator = json!({"format": "qiskit_labels", "qubits": 2, "text": "1.0 * ZZ\n"});
    let mut cases: Vec<(Value, &str)> = Vec::new();
    // A state specification needs a fermionic Hamiltonian, in every verb.
    cases.push((
        json!({"verb": "prepare", "hamiltonian": operator, "state": {"kind": "hf"}}),
        "FCIDUMP",
    ));
    cases.push((
        json!({"verb": "estimate", "hamiltonian": operator, "state": {"kind": "hf"},
            "estimator": {"kind": "exact"}}),
        "FCIDUMP",
    ));
    cases.push((
        json!({"verb": "solve", "hamiltonian": operator,
            "initial_state": {"prepared": {"kind": "hf"}},
            "method": {"kind": "subspace_expansion"}}),
        "FCIDUMP",
    ));
    cases.push((
        json!({"verb": "compile", "hamiltonian": operator,
            "construction": {"kind": "trotter", "time": 0.1},
            "initial_state": {"system": {"prepared": {"kind": "hf"}}}}),
        "FCIDUMP",
    ));
    cases.push((
        json!({"verb": "compile", "hamiltonian": h2(),
            "construction": {"kind": "trotter", "time": 0.1},
            "initial_state": {"system": {"prepared": {"kind": "mps", "ordering": [1, 0]}}}}),
        "site order",
    ));
    let mut exported = prepare_task(&json!({"kind": "hf"}));
    exported["export"] = json!(["qasm3"]);
    cases.push((exported, "circuit: true"));
    let mut entropies = prepare_task(&json!({"kind": "hf"}));
    entropies["entropies"] = json!(true);
    cases.push((entropies, "matrix-product state"));
    let ceiling = qemicore_stateprep::sum_of_slaters::MAX_DETERMINANTS;
    let limit = format!("between 1 and {ceiling}");
    cases.push((
        prepare_task(&json!({"kind": "mp2", "max_determinants": 0})),
        &limit,
    ));
    cases.push((
        prepare_task(&json!({"kind": "ci", "source": {"kind": "casci"},
            "max_determinants": ceiling + 1})),
        &limit,
    ));
    cases.push((
        prepare_task(&json!({"kind": "determinants", "terms": []})),
        &limit,
    ));
    let many: Vec<Value> = (0..=ceiling)
        .map(|_| json!({"bits": "1100", "coefficient": 0.0}))
        .collect();
    cases.push((
        prepare_task(&json!({"kind": "determinants", "terms": many})),
        &limit,
    ));
    cases.push((
        prepare_task(&json!({"kind": "determinants",
            "terms": [{"bits": "11x0", "coefficient": 1.0}]})),
        "string of 0 and 1",
    ));
    let mut target = estimate_task(&json!({"kind": "exact"}));
    target["target"] = json!({"epsilon": 0.01, "delta": 0.05});
    cases.push((target, "samples nothing"));

    for (task, part) in cases {
        let error = refused(&task);
        assert!(
            matches!(error, QError::InvalidInput { .. }),
            "{task}: {error}"
        );
        assert!(error.to_string().contains(part), "{task}: {error}");
    }
}

#[test]
fn a_method_with_the_wrong_unitary_sampling_or_assumptions_is_refused_before_an_identity() {
    let mut cases: Vec<(Value, &str)> = Vec::new();
    let with = |method: Value, key: &str, value: Value| {
        let mut task = solve_task(&method);
        task[key] = value;
        task
    };
    let krylov = json!({"kind": "krylov", "dimension": 2, "step": 0.5});
    let chebyshev = json!({"kind": "krylov", "basis": "chebyshev", "dimension": 2});
    let spe = json!({"kind": "statistical_phase_estimation", "precision": 0.01});
    let floor = json!({"overlap": 0.9});
    cases.push((
        solve_task(&json!({"kind": "krylov", "dimension": 2})),
        "give `step`",
    ));
    cases.push((
        with(krylov.clone(), "unitary", json!({"kind": "walk"})),
        "chebyshev",
    ));
    cases.push((
        with(chebyshev.clone(), "unitary", json!({"kind": "exact"})),
        "`walk`",
    ));
    cases.push((
        solve_task(&json!({"kind": "krylov", "basis": "chebyshev", "dimension": 2, "step": 0.5})),
        "no evolution time",
    ));
    cases.push((
        with(krylov.clone(), "sampling", json!("guaranteed")),
        "no finite-sample",
    ));
    cases.push((
        with(
            json!({"kind": "subspace_expansion"}),
            "sampling",
            json!("guaranteed"),
        ),
        "no finite-sample",
    ));
    cases.push((
        with(
            json!({"kind": "subspace_expansion"}),
            "unitary",
            json!({"kind": "exact"}),
        ),
        "applies no unitary",
    ));
    cases.push((solve_task(&spe), "does not make it"));
    cases.push((with(krylov, "assumptions", floor.clone()), "does not read"));
    cases.push((
        with(
            spe.clone(),
            "assumptions",
            json!({"overlap": 0.9, "gap": 0.1}),
        ),
        "does not read",
    ));
    cases.push((
        with(
            json!({"kind": "gaussian_filter", "precision": 0.01}),
            "assumptions",
            floor,
        ),
        "solve.assumptions.gap",
    ));
    let mut walked = with(spe, "assumptions", json!({"overlap": 0.9}));
    walked["unitary"] = json!({"kind": "walk"});
    cases.push((walked, "chooses"));
    // The two fitted-signal methods: QCELS states its error given an
    // overlap floor, ODMD reads no assumption, and neither takes the walk.
    let qcels = json!({"kind": "qcels", "precision": 0.01});
    let odmd = json!({"kind": "odmd", "snapshots": 8});
    cases.push((solve_task(&qcels), "does not make it"));
    cases.push((
        with(odmd.clone(), "assumptions", json!({"overlap": 0.9})),
        "does not read",
    ));
    let mut walked = with(qcels.clone(), "assumptions", json!({"overlap": 0.9}));
    walked["unitary"] = json!({"kind": "walk"});
    cases.push((walked, "chooses"));
    let mut walked = solve_task(&odmd);
    walked["unitary"] = json!({"kind": "walk"});
    cases.push((walked, "chooses"));

    for (task, part) in cases {
        let error = refused(&task);
        assert!(
            matches!(error, QError::InvalidInput { .. }),
            "{task}: {error}"
        );
        assert!(error.to_string().contains(part), "{task}: {error}");
    }
    // A guaranteed shot count for a method whose sample condition has no
    // constants is unsupported, not remapped to another sampling.
    for method in [
        with(qcels, "assumptions", json!({"overlap": 0.9})),
        solve_task(&odmd),
    ] {
        let mut task = method;
        task["sampling"] = json!("guaranteed");
        let error = refused(&task);
        assert!(
            matches!(&error, QError::Unsupported { what, .. } if what.contains("guaranteed")),
            "{task}: {error}"
        );
    }
}

#[test]
fn every_ceiling_is_refused_in_the_words_of_the_crate_that_holds_it() {
    use qemicore_estim::{exact, krylov, measure, rdm};
    use qemicore_stateprep::{dmrg, system};
    let state = |hamiltonian: Value, state: Value| json!({"verb": "prepare", "hamiltonian": hamiltonian, "state": state});
    let cases = [
        // More orbitals than a determinant word holds.
        (
            state(wide(system::MAX_ORBITALS + 1, 2), json!({"kind": "hf"})),
            format!("MAX_ORBITALS is {}", system::MAX_ORBITALS),
        ),
        // A sector the dense CI cannot hold: C(8,4)^2 = 4900 determinants.
        (
            state(
                wide(8, 8),
                json!({"kind": "ci", "source": {"kind": "casci"}}),
            ),
            format!(
                "casci::MAX_DETERMINANTS is {}",
                qemicore_corr::casci::MAX_DETERMINANTS
            ),
        ),
        (
            state(wide(dmrg::MAX_ORBITALS + 1, 2), json!({"kind": "mps"})),
            format!("stops at {} orbitals", dmrg::MAX_ORBITALS),
        ),
        (
            state(
                wide(2, 2),
                json!({"kind": "mps", "max_bond": dmrg::MAX_BOND + 1}),
            ),
            format!("between 1 and {}", dmrg::MAX_BOND),
        ),
        (
            json!({"verb": "estimate", "hamiltonian": wide(rdm::MAX_SPIN_ORBITALS / 2 + 1, 2),
                "state": {"kind": "hf"}, "estimator": {"kind": "exact"}}),
            format!("MAX_SPIN_ORBITALS is {}", rdm::MAX_SPIN_ORBITALS),
        ),
        (
            json!({"verb": "solve", "hamiltonian": wide(measure::MAX_QUBITS / 2 + 1, 2),
                "initial_state": {"prepared": {"kind": "hf"}},
                "method": {"kind": "krylov", "dimension": 2, "step": 0.5}}),
            format!("MAX_QUBITS is {}", measure::MAX_QUBITS),
        ),
        // The exact-evolution oracle needs the spectrum, which stops sooner:
        // at the whole space of ten qubits, or at a sector of 5000 states
        // above them. Ten electrons in ten orbitals are 63 504.
        (
            json!({"verb": "solve", "hamiltonian": wide(measure::MAX_QUBITS / 2, 10),
                "initial_state": {"prepared": {"kind": "hf"}},
                "method": {"kind": "krylov", "dimension": 2, "step": 0.5}}),
            format!("at most {} qubits", exact::MAX_EXACT_QUBITS),
        ),
        (
            solve_task(
                &json!({"kind": "krylov", "dimension": krylov::MAX_DIMENSION + 1,
                "step": 0.5}),
            ),
            format!("{}", krylov::MAX_DIMENSION),
        ),
    ];
    for (task, part) in cases {
        let error = failed(&task);
        assert!(
            matches!(
                error,
                QError::Unsupported { .. } | QError::InvalidInput { .. }
            ),
            "{task}: {error}"
        );
        let text = serde_json::to_string(&error).unwrap();
        assert!(text.contains(&part), "{part}: {text}");
    }
    // What a state must be and is not: outside the sector, not normalised,
    // on another register.
    for (terms, part) in [
        (
            json!([{"bits": "1000", "coefficient": 1.0}]),
            "outside the sector",
        ),
        (json!([{"bits": "1100", "coefficient": 0.9}]), "normalise"),
        (
            json!([{"bits": "110", "coefficient": 1.0}]),
            "4 spin orbitals",
        ),
        (
            json!([{"bits": "1100", "coefficient": 0.6}, {"bits": "1100", "coefficient": 0.8}]),
            "listed twice",
        ),
    ] {
        let error = failed(&prepare_task(
            &json!({"kind": "determinants", "terms": terms}),
        ));
        assert!(error.to_string().contains(part), "{error}");
    }
}

#[test]
fn cancellation_and_the_memory_budget_are_the_contexts() {
    let task = prepare_task(&json!({"kind": "ci", "source": {"kind": "casci"}}));
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert!(matches!(
        execute_json(&ctx, &request(&task)),
        Err(QError::Cancelled { .. })
    ));
    // The dense CI admits a megabyte class; 64 KiB holds the document and
    // refuses the solver, with the request's id on the refusal.
    let small = Ctx::new().with_memory_limit(64 << 10);
    let execution = execute_json(&small, &request(&task)).expect("an identity");
    assert_eq!(execution.exit_code, 12);
    let document: Value = serde_json::from_str(&execution.document).unwrap();
    assert_eq!(document["error_code"], "MEM_EXCEEDED");
    assert_eq!(document["content_hash"], run(&task).content_hash);
    assert_eq!(small.memory().used(), 0);
}

#[test]
fn the_capability_block_reads_the_new_ceilings_from_the_crates() {
    use qemicore_estim::{measure, rdm};
    use qemicore_stateprep::{dmrg, mps_prep, overlap, sum_of_slaters, system};
    let block = capabilities();
    assert_eq!(block["entry_points"]["cli"]["prepare"], "qemicore prepare");
    assert_eq!(
        block["entry_points"]["cli"]["estimate"],
        "qemicore estimate"
    );
    assert_eq!(block["entry_points"]["cli"]["solve"], "qemicore solve");

    // Every kind of state the request type has, and no other: each name the
    // block lists parses as a specification, and the count is the enum's.
    let kinds = block["states"]["kinds"].as_object().expect("a map");
    let names: Vec<&str> = kinds.keys().map(String::as_str).collect();
    assert_eq!(names, ["ci", "determinants", "hf", "mp2", "mps"]);
    for spec in [
        StateSpec::Hf {},
        StateSpec::Mp2 {
            max_determinants: 1,
        },
        StateSpec::Ci {
            source: CiSource::Casci {},
            max_determinants: 1,
        },
        StateSpec::Mps {
            max_bond: 1,
            cutoff: 0.0,
            sweeps: 1,
            energy_tolerance: 1e-9,
            ordering: None,
            seed: 0,
        },
        StateSpec::Determinants { terms: Vec::new() },
    ] {
        assert!(kinds.contains_key(spec.name()), "{}", spec.name());
    }
    assert_eq!(block["states"]["max_orbitals"], system::MAX_ORBITALS);
    assert_eq!(kinds["mps"]["max_orbitals"], dmrg::MAX_ORBITALS);
    assert_eq!(kinds["mps"]["max_bond"], dmrg::MAX_BOND);
    assert_eq!(kinds["mps"]["default_max_bond"], dmrg::DEFAULT_MAX_BOND);
    assert_eq!(
        kinds["ci"]["sources"]["casci"]["max_sector_determinants"],
        qemicore_corr::casci::MAX_DETERMINANTS
    );
    assert_eq!(kinds["mp2"]["canonical_tolerance"], CANONICAL_TOLERANCE);
    for kind in ["mp2", "ci", "determinants"] {
        assert_eq!(
            kinds[kind]["max_determinants"],
            sum_of_slaters::MAX_DETERMINANTS
        );
    }

    let prepare = &block["prepare"];
    assert_eq!(
        prepare["circuit"]["mps_prep"]["max_bond"],
        mps_prep::MAX_BOND
    );
    assert_eq!(
        prepare["overlap"]["max_trial_determinants"],
        overlap::MAX_TRIAL_DETERMINANTS
    );
    assert_eq!(
        prepare["overlap"]["kinds"],
        json!(["exact", "lower_bound", "estimate"])
    );

    let estimate = &block["estimate"];
    assert_eq!(estimate["max_qubits"], rdm::MAX_SPIN_ORBITALS);
    assert_eq!(estimate["max_shots"], measure::MAX_SHOTS);
    let estimators: Vec<&str> = estimate["estimators"]
        .as_object()
        .expect("a map")
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        estimators,
        [
            "exact",
            "fermionic_shadows",
            "grouped_pauli",
            "pauli_shadows"
        ]
    );

    let document = crate::capabilities_document().expect("assembles");
    assert_eq!(document["quantum"], block);
}

#[test]
fn the_capability_block_lists_the_solvers_as_resolution_reads_them() {
    use qemicore_estim::{exact, hadamard_test, krylov, measure, subspace_expansion};
    let block = capabilities();
    let solve = &block["solve"];
    assert_eq!(solve["max_qubits"], measure::MAX_QUBITS);
    assert_eq!(
        solve["classical_default"]["max_qubits"],
        exact::MAX_EXACT_QUBITS
    );
    assert_eq!(solve["unitary"]["max_depth"], hadamard_test::MAX_DEPTH);
    let methods = solve["methods"].as_object().expect("a map");
    let names: Vec<&str> = methods.keys().map(String::as_str).collect();
    assert_eq!(
        names,
        [
            "gaussian_filter",
            "krylov",
            "odmd",
            "qcels",
            "robust_phase_estimation",
            "sample_based_diagonalisation",
            "statistical_phase_estimation",
            "subspace_expansion"
        ]
    );
    assert_eq!(methods["krylov"]["max_dimension"], krylov::MAX_DIMENSION);
    assert_eq!(
        methods["subspace_expansion"]["max_operators"],
        subspace_expansion::MAX_OPERATORS
    );
    // What the block says a method reads is what resolution demands of it.
    for (name, entry) in methods {
        let listed: Vec<&str> = entry["assumptions"]
            .as_array()
            .expect("a list")
            .iter()
            .map(|a| a.as_str().unwrap())
            .collect();
        let method: Method = serde_json::from_value(match name.as_str() {
            "krylov" => json!({"kind": name, "dimension": 2, "step": 0.5}),
            "odmd" => json!({"kind": name, "snapshots": 8}),
            "subspace_expansion" | "sample_based_diagonalisation" => json!({"kind": name}),
            _ => json!({"kind": name, "precision": 0.1}),
        })
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        let assumptions = Assumptions {
            overlap: listed.contains(&"overlap").then_some(0.9),
            gap: listed.contains(&"gap").then_some(0.5),
            prior: listed.contains(&"prior").then_some(PriorSpec {
                energy: 0.0,
                radius: 0.1,
            }),
        };
        solve::resolve_assumptions_for_test(&method, &assumptions)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

/// A circuit-mode solve writes its method's circuit when asked: the
/// Hadamard test of one application, which parses back as the circuit the
/// result describes; a request that asks for none is the request it was;
/// the oracle and a method without a unitary are refused by field.
#[test]
fn a_solve_exports_the_circuit_of_its_method_where_it_has_one() {
    let krylov = json!({"kind": "krylov", "dimension": 3, "step": 0.4});
    let mut trotter = solve_task(&krylov);
    trotter["unitary"] = json!({"kind": "trotter", "order": 2, "steps": 2});
    let plain = run(&trotter);
    assert_eq!(plain.status, Status::Ok);
    let Some(Data::Solve(without)) = &plain.data else {
        panic!("not a solve");
    };
    assert!(without.circuit.is_none());
    assert!(
        serde_json::to_value(without.as_ref())
            .unwrap()
            .get("circuit")
            .is_none()
    );
    assert!(plain.identity["task"].get("export").is_none());

    let mut asked = trotter.clone();
    asked["export"] = json!(["qir", "qasm3", "qasm3"]);
    let response = run(&asked);
    assert_eq!(response.status, Status::Ok, "{:?}", response.error);
    assert_ne!(response.content_hash, plain.content_hash);
    assert_eq!(response.identity["task"]["export"], json!(["qasm3", "qir"]));
    assert_eq!(response.identity["task"]["qir_version"], 1);
    let Some(Data::Solve(data)) = &response.data else {
        panic!("not a solve");
    };
    // The energy does not depend on what was written out.
    assert_eq!(data.solution, without.solution);
    let circuit = data.circuit.as_ref().expect("a circuit");
    assert_eq!(circuit.kind, "hadamard_test");
    assert_eq!(circuit.unitary, "trotter");
    assert_eq!(circuit.evolution_time, Some(0.4));
    assert_eq!((circuit.system_qubits, circuit.ancilla), (4, 4));
    assert_eq!((circuit.qubits, circuit.clbits, circuit.power), (5, 1, 1));
    assert!(!circuit.prepares_initial_state);
    let text = circuit.exports.qasm3.as_ref().expect("qasm3");
    let parsed = qemicore_interop::qasm3::run(&Ctx::new(), text).expect("parses back");
    assert_eq!(parsed.qubits(), 5);
    assert_eq!(parsed.len(), circuit.instructions);
    assert_eq!(parsed.count(|_| true) + 1, circuit.instructions);
    assert!(circuit.exports.qir.is_some());

    // The walk operator, for the Chebyshev basis.
    let mut walk = solve_task(&json!({"kind": "krylov", "basis": "chebyshev", "dimension": 3}));
    walk["export"] = json!(["qasm3"]);
    let response = run(&walk);
    assert_eq!(response.status, Status::Ok, "{:?}", response.error);
    let Some(Data::Solve(data)) = &response.data else {
        panic!("not a solve");
    };
    let circuit = data.circuit.as_ref().expect("a circuit");
    assert_eq!(circuit.unitary, "walk");
    assert_eq!(circuit.evolution_time, None);
    assert!(circuit.qubits > 5);
    assert!(circuit.exports.qasm3.is_some() && circuit.exports.qir.is_none());

    // A method that chooses its own evolution time reports the one it ran.
    let mut qcels = solve_task(&json!({"kind": "qcels", "precision": 0.05}));
    qcels["unitary"] = json!({"kind": "trotter"});
    qcels["assumptions"] = json!({"overlap": 0.8});
    qcels["export"] = json!(["qasm3"]);
    let response = run(&qcels);
    assert_eq!(response.status, Status::Ok, "{:?}", response.error);
    let Some(Data::Solve(data)) = &response.data else {
        panic!("not a solve");
    };
    let DetailDoc::Qcels { tau, .. } = &data.detail else {
        panic!("not QCELS");
    };
    assert_eq!(data.circuit.as_ref().unwrap().evolution_time, Some(*tau));

    // No circuit to write: the oracle, and a method that applies no unitary.
    let mut oracle = solve_task(&krylov);
    oracle["export"] = json!(["qasm3"]);
    let message = refused(&oracle).to_string();
    assert!(
        message.contains("solve.export") && message.contains("oracle"),
        "{message}"
    );
    let mut expansion = solve_task(&json!({"kind": "subspace_expansion"}));
    expansion["export"] = json!(["qasm3"]);
    let message = refused(&expansion).to_string();
    assert!(message.contains("applies no unitary"), "{message}");
    // A QIR version without a QIR export is refused as on the other verbs.
    let mut version = trotter;
    version["qir_version"] = json!(2);
    assert!(refused(&version).to_string().contains("solve.qir_version"));
}
