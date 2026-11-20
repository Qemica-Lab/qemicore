//! The prepare, estimate and solve verbs as documents: one request is one id
//! and one result, byte for byte, at every thread count; a default spelled
//! out is the default left out; and a state specification names the same
//! state to every verb that takes one.

mod quantum_support;

use qemicore::common::ctx::Ctx;
use qemicore::estim::subspace;
use qemicore::stateprep::{dmrg, overlap, sum_of_slaters};
use qemicore::workflow::quantum;
use quantum_support::{H2, data, document, dump, fermion, request, systems};
use serde_json::{Value, json};

fn requests() -> Vec<(&'static str, Value)> {
    let h4 = dump(&systems::hydrogen_chain(4, 1.8));
    let ci = json!({"kind": "ci", "source": {"kind": "casci"}, "max_determinants": 6});
    vec![
        (
            // The DMRG and the exact diagonalisation both run on the pool.
            "prepare mps",
            json!({"verb": "prepare", "hamiltonian": fermion(&h4),
                "state": {"kind": "mps", "max_bond": 12, "seed": 4},
                "overlap": {}, "entropies": true, "circuit": true, "export": ["qasm3"]}),
        ),
        (
            "prepare sci",
            json!({"verb": "prepare", "hamiltonian": fermion(&h4),
                "state": {"kind": "ci", "source": {"kind": "sci", "epsilon1": 1e-3},
                          "max_determinants": 10},
                "overlap": {}, "circuit": true, "export": ["qasm3", "qir"]}),
        ),
        (
            // Groups are sampled in parallel, each from its own stream.
            "estimate grouped",
            json!({"verb": "estimate", "hamiltonian": fermion(&h4), "state": ci,
                "estimator": {"kind": "grouped_pauli", "shots": 30_000},
                "two_body": true, "seed": 9, "target": {"epsilon": 0.02, "delta": 0.05}}),
        ),
        (
            "estimate pauli shadows",
            json!({"verb": "estimate", "hamiltonian": fermion(H2), "state": {"kind": "mp2"},
                "estimator": {"kind": "pauli_shadows", "snapshots": 6000, "batches": 4},
                "two_body": true, "seed": 9}),
        ),
        (
            "estimate fermionic shadows",
            json!({"verb": "estimate", "hamiltonian": fermion(&h4), "state": ci,
                "estimator": {"kind": "fermionic_shadows", "snapshots": 3000}, "seed": 9}),
        ),
        (
            "solve krylov",
            json!({"verb": "solve", "hamiltonian": fermion(&h4),
                "initial_state": {"prepared": ci},
                "method": {"kind": "krylov", "dimension": 3, "step": 0.4, "threshold": 1e-3},
                "sampling": {"fixed": 4000}, "seed": 9}),
        ),
        (
            "solve statistical",
            json!({"verb": "solve", "hamiltonian": fermion(H2),
                "initial_state": {"prepared": {"kind": "hf"}},
                "method": {"kind": "statistical_phase_estimation", "precision": 0.02},
                "sampling": "guaranteed", "seed": 9, "assumptions": {"overlap": 0.9}}),
        ),
        (
            "solve expansion",
            json!({"verb": "solve", "hamiltonian": fermion(H2),
                "initial_state": {"prepared": {"kind": "hf"}},
                "method": {"kind": "subspace_expansion", "pool": {"doubles": true},
                           "threshold": 1e-2},
                "sampling": {"fixed": 20_000}, "seed": 9}),
        ),
        (
            "compile from a prepared state",
            json!({"verb": "compile", "hamiltonian": fermion(H2),
                "construction": {"kind": "qpe", "bits": 3, "over": {"kind": "walk"}},
                "initial_state": {"system": {"prepared":
                    {"kind": "ci", "source": {"kind": "casci"}, "max_determinants": 2}}},
                "export": ["qasm3"]}),
        ),
    ]
}

/// **One request, one result, at 1, 2 and 8 threads and on a second run.**
/// The documents are compared as bytes.
#[test]
fn a_result_is_the_same_bytes_at_every_thread_count() {
    for (name, task) in requests() {
        let text = request(&task);
        let mut documents = Vec::new();
        for threads in [1, 2, 8, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("a pool");
            let execution = pool
                .install(|| quantum::execute_json(&Ctx::new(), &text))
                .expect("an identity");
            assert_eq!(execution.exit_code, 0, "{name}: {}", execution.document);
            documents.push(execution.document);
        }
        for other in &documents[1..] {
            assert!(
                *other == documents[0],
                "{name}: the result depends on the run"
            );
        }
        // And the result names nothing of the run.
        let parsed: Value = serde_json::from_str(&documents[0]).expect("JSON");
        let keys: Vec<&str> = parsed
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            keys,
            [
                "content_hash",
                "data",
                "error",
                "error_code",
                "identity",
                "schema",
                "status",
                "version"
            ],
            "{name}"
        );
        // The identity holds the digest of the dump, never the dump.
        assert!(!parsed["identity"].to_string().contains("NORB"), "{name}");
    }
}

fn id(task: &Value) -> String {
    let (parsed, _) = document(task);
    parsed["content_hash"].as_str().expect("an id").to_owned()
}

/// **A default spelled out and a default left out are one request**, for
/// each new verb, and the defaults are the crates' own.
#[test]
fn a_default_spelled_out_is_the_default_left_out() {
    let hamiltonian = fermion(H2);
    let spelled_hamiltonian =
        json!({"format": "fcidump", "text": H2, "qubits": null, "core_energy": true});
    let mps = json!({"kind": "mps"});
    let spelled_mps = json!({"kind": "mps", "max_bond": dmrg::DEFAULT_MAX_BOND, "cutoff": 0.0,
        "sweeps": dmrg::DEFAULT_MAX_SWEEPS, "energy_tolerance": dmrg::DEFAULT_ENERGY_TOLERANCE,
        "ordering": null, "seed": 0});

    let sparse = json!({"verb": "prepare", "hamiltonian": hamiltonian, "state": mps,
        "overlap": {}});
    let spelled = json!({"verb": "prepare", "hamiltonian": spelled_hamiltonian,
        "state": spelled_mps, "circuit": false, "export": [], "entropies": false,
        "overlap": {"confidence": overlap::DEFAULT_CONFIDENCE, "exact": true,
            "ground_lower_bound": null, "excited_lower_bound": null,
            "ground_estimate": null, "gap_estimate": null}});
    assert_eq!(id(&sparse), id(&spelled));
    // The identity is the dump's order whether or not it is written out.
    let mut explicit = sparse.clone();
    explicit["state"]["ordering"] = json!([0, 1]);
    assert_eq!(id(&sparse), id(&explicit));
    let mut moved = sparse.clone();
    moved["state"]["ordering"] = json!([1, 0]);
    assert_ne!(id(&sparse), id(&moved));

    let ci = json!({"kind": "ci", "source": {"kind": "sci", "epsilon1": 1e-4}});
    let spelled_ci = json!({"kind": "ci",
        "source": {"kind": "sci", "epsilon1": 1e-4, "epsilon2": 1e-8},
        "max_determinants": sum_of_slaters::MAX_DETERMINANTS});
    let sparse = json!({"verb": "estimate", "hamiltonian": hamiltonian, "state": ci,
        "estimator": {"kind": "grouped_pauli", "shots": 2000}});
    let spelled = json!({"verb": "estimate", "hamiltonian": spelled_hamiltonian,
        "state": spelled_ci,
        "estimator": {"kind": "grouped_pauli", "commutation": "qwc",
            "allocation": "weight_proportional", "shots": 2000},
        "seed": 0, "two_body": false, "target": null, "force_cost": null});
    assert_eq!(id(&sparse), id(&spelled));
    let shadows = |batches: Value| {
        let mut estimator = json!({"kind": "pauli_shadows", "snapshots": 500});
        if !batches.is_null() {
            estimator["batches"] = batches;
        }
        json!({"verb": "estimate", "hamiltonian": hamiltonian, "state": {"kind": "hf"},
            "estimator": estimator})
    };
    assert_eq!(id(&shadows(Value::Null)), id(&shadows(json!(1))));
    assert_ne!(id(&shadows(Value::Null)), id(&shadows(json!(2))));

    let sparse = json!({"verb": "solve", "hamiltonian": hamiltonian,
        "initial_state": {"prepared": {"kind": "hf"}},
        "method": {"kind": "krylov", "dimension": 2, "step": 0.5}});
    let spelled = json!({"verb": "solve", "hamiltonian": spelled_hamiltonian,
        "initial_state": {"prepared": {"kind": "hf"}},
        "method": {"kind": "krylov", "basis": "real_time", "dimension": 2, "step": 0.5,
            "threshold": subspace::DEFAULT_THRESHOLD},
        "unitary": {"kind": "exact"}, "sampling": "analytic", "seed": 0,
        "assumptions": {"overlap": null, "gap": null, "prior": null}});
    assert_eq!(id(&sparse), id(&spelled));
    let trotter = |unitary: Value| {
        json!({"verb": "solve", "hamiltonian": hamiltonian,
            "initial_state": {"basis": "1100"},
            "method": {"kind": "robust_phase_estimation", "precision": 0.05},
            "unitary": unitary, "assumptions": {"overlap": 0.9}})
    };
    assert_eq!(
        id(&trotter(json!({"kind": "trotter"}))),
        id(&trotter(
            json!({"kind": "trotter", "order": 2, "steps": 1,})
        )),
    );
    // The Chebyshev basis resolves to the walk, which is then its spelling.
    let chebyshev = |unitary: Value| {
        json!({"verb": "solve", "hamiltonian": hamiltonian,
            "initial_state": {"basis": "1100"},
            "method": {"kind": "krylov", "basis": "chebyshev", "dimension": 2},
            "unitary": unitary})
    };
    assert_eq!(
        id(&chebyshev(Value::Null)),
        id(&chebyshev(json!({"kind": "walk"})))
    );
}

/// **The id moves with the seed, the shots and the state, and with nothing
/// else.**
#[test]
fn the_identity_moves_with_the_seed_the_shots_and_the_state() {
    let estimate = |shots: u64, seed: u64, state: Value| {
        json!({"verb": "estimate", "hamiltonian": fermion(H2), "state": state,
            "estimator": {"kind": "grouped_pauli", "shots": shots}, "seed": seed})
    };
    let base = estimate(2000, 1, json!({"kind": "hf"}));
    assert_eq!(id(&base), id(&base.clone()));
    assert_ne!(id(&base), id(&estimate(2000, 2, json!({"kind": "hf"}))));
    assert_ne!(id(&base), id(&estimate(2001, 1, json!({"kind": "hf"}))));
    assert_ne!(id(&base), id(&estimate(2000, 1, json!({"kind": "mp2"}))));
    // A different seed is a different sample, not only a different name.
    let energy = |task: &Value| data(task)["energy"]["value"].as_f64().unwrap();
    assert!((energy(&base) - energy(&estimate(2000, 2, json!({"kind": "hf"})))).abs() > 1e-9);
    // The seed of a matrix-product state belongs to the state.
    let mps = |seed: u64| {
        json!({"verb": "prepare", "hamiltonian": fermion(H2),
            "state": {"kind": "mps", "seed": seed}})
    };
    assert_ne!(id(&mps(0)), id(&mps(1)));
    let solve = |sampling: Value, seed: u64| {
        json!({"verb": "solve", "hamiltonian": fermion(H2),
            "initial_state": {"prepared": {"kind": "hf"}},
            "method": {"kind": "subspace_expansion"}, "sampling": sampling, "seed": seed})
    };
    assert_ne!(
        id(&solve(json!({"fixed": 4000}), 0)),
        id(&solve(json!({"fixed": 4000}), 1))
    );
    assert_ne!(
        id(&solve(json!({"fixed": 4000}), 0)),
        id(&solve(json!({"fixed": 4001}), 0))
    );
    assert_ne!(
        id(&solve(json!({"fixed": 4000}), 0)),
        id(&solve(json!("analytic"), 0))
    );
}

/// **One specification, one state, in every verb.** The state's document —
/// energy, variance, source, cut, determinants — is the same value whether
/// the prepare, estimate, solve or compile verb resolved it.
#[test]
fn a_state_specification_names_the_same_state_to_every_verb() {
    let h4 = dump(&systems::hydrogen_chain(4, 1.8));
    for (text, spec) in [
        (
            h4.as_str(),
            json!({"kind": "ci", "source": {"kind": "sci", "epsilon1": 1e-3},
                   "max_determinants": 7}),
        ),
        (
            h4.as_str(),
            json!({"kind": "mps", "max_bond": 6, "seed": 8}),
        ),
        (H2, json!({"kind": "mp2"})),
    ] {
        let prepared = data(&json!({"verb": "prepare", "hamiltonian": fermion(text),
            "state": spec}))["state"]
            .take();
        let estimated = data(&json!({"verb": "estimate", "hamiltonian": fermion(text),
            "state": spec, "estimator": {"kind": "exact"}}));
        assert_eq!(estimated["state"], prepared, "{spec}");
        // And the energy observable sees that state.
        let energy = estimated["energy"]["value"].as_f64().unwrap();
        assert!(
            (energy - prepared["energy"].as_f64().unwrap()).abs() < 1e-9,
            "{spec}"
        );
        let solved = data(&json!({"verb": "solve", "hamiltonian": fermion(text),
            "initial_state": {"prepared": spec},
            "method": {"kind": "krylov", "dimension": 2, "step": 0.3}}));
        assert_eq!(solved["state"], prepared, "{spec}");
        assert!(
            (solved["mean_energy"].as_f64().unwrap() - prepared["energy"].as_f64().unwrap()).abs()
                < 1e-9,
            "{spec}"
        );
        let compiled = data(&json!({"verb": "compile", "hamiltonian": fermion(text),
            "construction": {"kind": "trotter", "time": 0.1},
            "initial_state": {"system": {"prepared": spec}}}));
        assert_eq!(compiled["preparation"]["state"], prepared, "{spec}");
        assert_eq!(compiled["preparation"]["system"], "prepared");
        let ancillas = compiled["preparation"]["ancillas"].as_u64().unwrap();
        let last = compiled["registers"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()
            .clone();
        if ancillas > 0 {
            assert_eq!(last["role"], "preparation");
            assert_eq!(last["len"], ancillas);
        } else {
            assert_ne!(last["role"], "preparation");
        }
    }
}
