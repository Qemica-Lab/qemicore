//! Unit tests of the quantum documents: resolution, identity and the refusals
//! that happen before and after an identity exists.
//!
//! The numerical end-to-end tests — phase estimation against exact
//! diagonalisation, the simulators against closed forms — are in the
//! workspace test crate (`tests/tests/quantum_*.rs`), which reaches this
//! module the way a library user does.

use super::*;

const H2: &str = include_str!("../../../qemicore-interop/tests/fixtures/h2_sto3g.fcidump");
const DECK: &str = include_str!("../../../qemicore-interop/tests/fixtures/water_b3lyp.gjf");

const BELL: &str = "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nbit[2] c;\n\
                    h q[0];\ncx q[0], q[1];\nc[0] = measure q[0];\nc[1] = measure q[1];\n";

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

fn simulate_task(text: &str) -> Value {
    json!({"verb": "simulate", "circuit": {"format": "qasm3", "text": text}})
}

#[test]
fn a_default_spelled_out_and_a_default_left_out_are_one_request() {
    let sparse = json!({"verb": "compile",
        "hamiltonian": {"format": "fcidump", "text": H2},
        "construction": {"kind": "qpe", "over": {"kind": "trotter", "time": 0.5}}});
    let defaults = qemicore_qir::optimize::Options::default();
    let spelled = json!({"verb": "compile",
        "hamiltonian": {"format": "fcidump", "text": H2, "qubits": null, "core_energy": true},
        "construction": {"kind": "qpe", "bits": 8, "measure": true,
            "over": {"kind": "trotter", "time": 0.5, "order": 2, "steps": 1}},
        "initial_state": null,
        "optimize": {"enabled": true, "angle_tolerance": defaults.angle_tolerance,
            "max_rounds": defaults.max_rounds, "resynthesize": false},
        "export": []});
    let a = resolve(&parse(&request(&sparse)).unwrap()).unwrap();
    let b = resolve(&parse(&request(&spelled)).unwrap()).unwrap();
    assert_eq!(a, b);
    assert_eq!(identify(&a).unwrap(), identify(&b).unwrap());
    // Resolution is a fixed point: what is hashed is what a second pass sees.
    assert_eq!(resolve(&a).unwrap(), a);
    // The defaults are the crates', read and not restated.
    let Task::Compile(compile) = &a.task else {
        panic!("not a compile")
    };
    assert_eq!(
        compile.construction,
        Construction::Qpe {
            bits: qemicore_qir::qpe::Options::default().bits,
            measure: qemicore_qir::qpe::Options::default().measure,
            over: Unitary::Trotter(Trotter {
                time: 0.5,
                order: qemicore_qir::trotter::Options::default().order,
                steps: qemicore_qir::trotter::Options::default().steps,
                error: None,
            }),
        }
    );

    let sparse = simulate_task(BELL);
    let mut spelled = sparse.clone();
    for (key, value) in [
        ("backend", json!("auto")),
        ("seed", json!(0)),
        ("shots", json!(0)),
        ("sample_qubits", Value::Null),
        ("mps", Value::Null),
        ("observables", json!([])),
    ] {
        spelled[key] = value;
    }
    assert_eq!(run(&sparse).content_hash, run(&spelled).content_hash);

    // The mps defaults are written in when that backend is asked for.
    let mut bare = simulate_task(BELL);
    bare["backend"] = json!("mps");
    let mut explicit = bare.clone();
    explicit["mps"] = json!({"max_bond": qemicore_sim::mps::DEFAULT_MAX_BOND, "cutoff": 0.0});
    assert_eq!(run(&bare).content_hash, run(&explicit).content_hash);
    let mut narrower = bare.clone();
    narrower["mps"] = json!({"max_bond": 2});
    assert_ne!(run(&bare).content_hash, run(&narrower).content_hash);
}

#[test]
fn the_identity_moves_with_the_seed_and_the_sources_and_with_nothing_else() {
    let base = simulate_task(BELL);
    let id = |task: &Value| run(task).content_hash;
    let mut seeded = base.clone();
    seeded["seed"] = json!(1);
    assert_ne!(id(&base), id(&seeded));
    // One byte of the source, even of its white space, is another request:
    // the identity is of the text that was given, not of a reading of it.
    assert_ne!(id(&base), id(&simulate_task(&format!("{BELL}\n"))));
    assert_eq!(id(&base), id(&base.clone()));

    // The order exports are asked for in is not part of what is asked for.
    let compile = |export: Value| {
        json!({"verb": "compile", "hamiltonian": {"format": "fcidump", "text": H2},
            "construction": {"kind": "trotter", "time": 0.1}, "export": export})
    };
    let forward = run(&compile(json!(["qasm3", "qir"])));
    let backward = run(&compile(json!(["qir", "qasm3", "qir"])));
    assert_eq!(forward.content_hash, backward.content_hash);
    assert_ne!(forward.content_hash, id(&compile(json!(["qasm3"]))));

    // The identity holds the digest of a source and not the source.
    let identity = serde_json::to_string(&forward.identity).unwrap();
    assert!(!identity.contains("NORB"), "{identity}");
    let text = &forward.identity["task"]["hamiltonian"]["text"];
    assert_eq!(text["bytes"], H2.len());
    assert_eq!(
        text["blake3"],
        blake3::hash(H2.as_bytes()).to_hex().to_string()
    );
    assert_eq!(forward.identity["version"], env!("CARGO_PKG_VERSION"));
}

#[test]
fn text_that_is_not_a_request_is_refused_with_the_names_it_could_have_used() {
    let hamiltonian = json!({"format": "fcidump", "text": H2});
    for (task, parts) in [
        (
            json!({"verb": "transpile"}),
            &["transpile", "compile", "simulate", "convert"][..],
        ),
        (
            json!({"verb": "compile", "hamiltonian": hamiltonian,
                "construction": {"kind": "qsvt"}}),
            &[
                "qsvt",
                "trotter",
                "block_encoding",
                "walk",
                "qpe",
                "state_prep",
            ],
        ),
        (
            json!({"verb": "compile", "hamiltonian": hamiltonian,
                "construction": {"kind": "qpe", "over": {"kind": "qdrift"}}}),
            &["qdrift", "walk", "trotter"],
        ),
        (
            json!({"verb": "compile", "hamiltonian": hamiltonian,
                "construction": {"kind": "walk", "time": 1.0}}),
            &["unknown field", "time"],
        ),
        (
            json!({"verb": "compile", "hamiltonian": hamiltonian,
                "construction": {"kind": "trotter", "time": 1.0, "stepz": 2}}),
            &["unknown field", "stepz", "steps"],
        ),
        (
            json!({"verb": "compile",
                "hamiltonian": {"format": "cirq", "text": "", "qubits": 2},
                "construction": {"kind": "walk"}}),
            &[
                "cirq",
                "fcidump",
                "openfermion_qubit",
                "qiskit_labels",
                "openfermion_fermion",
            ],
        ),
        (
            json!({"verb": "simulate", "circuit": {"format": "qasm3", "text": BELL},
                "backend": "density_matrix"}),
            &[
                "density_matrix",
                "auto",
                "statevector",
                "stabilizer",
                "mps",
                "logical",
            ],
        ),
        (
            json!({"verb": "simulate", "circuit": {"format": "quil", "text": BELL}}),
            &["quil", "qasm3", "qir"],
        ),
        (
            json!({"verb": "simulate", "circuit": {"format": "qasm3", "text": BELL},
                "threads": 4}),
            &["unknown field", "threads"],
        ),
        (
            json!({"verb": "convert", "from": "molpro_input", "text": ""}),
            &[
                "molpro_input",
                "gaussian_input",
                "orca_input",
                "pyscf_input",
            ],
        ),
    ] {
        let error = refused(&task);
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        let message = error.to_string();
        for part in parts {
            assert!(message.contains(part), "{part}: {message}");
        }
        // The JSON reader's position is kept.
        assert!(message.contains("line 1 column"), "{message}");
    }

    let wrong_schema = json!({"schema": "qemicore.quantum-request/2",
        "task": simulate_task(BELL)});
    let error = parse(&wrong_schema.to_string())
        .and_then(|r| resolve(&r))
        .unwrap_err();
    assert!(error.to_string().contains(REQUEST_SCHEMA), "{error}");
    let error = parse("{\"schema\": ").unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT");
    let extra = json!({"schema": REQUEST_SCHEMA, "task": simulate_task(BELL), "note": 1});
    assert!(parse(&extra.to_string()).is_err());
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one table of refusals, each a request and the words it is refused in"
)]
fn a_combination_of_fields_that_names_no_calculation_is_refused_before_it_has_an_id() {
    let hamiltonian = json!({"format": "fcidump", "text": H2});
    let labels = |extra: Value| {
        let mut source = json!({"format": "qiskit_labels", "text": "1.0 * ZZ\n"});
        for (key, value) in extra.as_object().unwrap() {
            source[key] = value.clone();
        }
        source
    };
    for (task, part) in [
        (
            json!({"verb": "compile", "construction": {"kind": "walk"}}),
            "needs a Hamiltonian",
        ),
        (
            json!({"verb": "compile", "hamiltonian": hamiltonian,
                "construction": {"kind": "state_prep", "amplitudes": [1.0, 0.0]}}),
            "takes no Hamiltonian",
        ),
        (
            json!({"verb": "compile",
                "construction": {"kind": "state_prep", "amplitudes": [1.0, 0.0]},
                "initial_state": {"system": {"basis": "0"}}}),
            "takes no initial state",
        ),
        (
            json!({"verb": "compile", "hamiltonian": hamiltonian,
                "construction": {"kind": "trotter", "time": 1.0},
                "initial_state": {"system": {"basis": "1100"}, "selection": "prepare"}}),
            "holds no walk",
        ),
        (
            json!({"verb": "compile", "hamiltonian": labels(json!({})),
                "construction": {"kind": "walk"}}),
            "give `qubits`",
        ),
        (
            json!({"verb": "compile", "hamiltonian": labels(json!({"qubits": 2,
                "core_energy": false})), "construction": {"kind": "walk"}}),
            "FCIDUMP only",
        ),
        (
            json!({"verb": "compile",
                "hamiltonian": {"format": "fcidump", "text": H2, "qubits": 4},
                "construction": {"kind": "walk"}}),
            "2·NORB",
        ),
        (
            json!({"verb": "simulate", "circuit": {"format": "qasm3", "text": BELL},
                "mps": {"max_bond": 8}}),
            "mps backend only",
        ),
        (
            json!({"verb": "simulate", "circuit": {"format": "qasm3", "text": BELL},
                "backend": "statevector", "mps": {}}),
            "mps backend only",
        ),
        (
            json!({"verb": "simulate", "circuit": {"format": "qasm3", "text": BELL},
                "sample_qubits": [0]}),
            "no shots",
        ),
        (
            json!({"verb": "simulate", "circuit": {"format": "qasm3", "text": BELL},
                "shots": MAX_SHOTS + 1}),
            "shots",
        ),
        (
            json!({"verb": "simulate", "circuit": {"format": "qasm3", "text": BELL},
                "observables": [{"name": "zz", "operator": labels(json!({}))}]}),
            "give `qubits`",
        ),
        (
            json!({"verb": "convert", "from": "fcidump", "text": H2}),
            "more than one format",
        ),
        (
            json!({"verb": "convert", "from": "qiskit_labels", "to": "openfermion_qubit",
                "text": "1.0 * ZZ\n"}),
            "give `qubits`",
        ),
        (
            json!({"verb": "convert", "from": "qasm3", "text": BELL, "qubits": 2}),
            "operator source",
        ),
        (
            json!({"verb": "convert", "from": "qasm3", "text": BELL, "accept_unmapped": true}),
            "only a deck",
        ),
    ] {
        let error = refused(&task);
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(error.to_string().contains(part), "{part}: {error}");
    }

    // A pair that is not offered names the ones that are.
    for (from, to, part) in [
        ("qasm3", "openfermion_qubit", "qasm3 converts to: qir"),
        (
            "openfermion_qubit",
            "openfermion_fermion",
            "converts to: qiskit_labels",
        ),
        ("gaussian_log", "foreign_job", "converts to: log_record"),
        ("foreign_job", "qasm3", "written, never read"),
        ("qasm3", "qasm3", "qasm3 converts to: qir"),
    ] {
        let error = refused(&json!({"verb": "convert", "from": from, "to": to, "text": ""}));
        assert_eq!(error.code(), "UNSUPPORTED", "{error}");
        assert!(error.to_string().contains(part), "{part}: {error}");
    }
    let error = refused(&json!({"verb": "convert", "from": "log_record", "text": ""}));
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
}

#[test]
fn a_source_that_does_not_parse_fails_with_its_line_and_keeps_the_id() {
    // Line 6 of the circuit, line 3 of the operator, line 5 of the dump: the
    // readers' own positions, not this module's.
    let circuit = BELL.replace("cx q[0], q[1];", "cx q[0], q[7];");
    let error = failed(&simulate_task(&circuit));
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("line 6"), "{error}");

    // An `input` parameter: gate definitions are read since the importer
    // was checked against Qiskit's output, so the construct refused by name
    // here is a run-time input the program would have to be given.
    let unsupported = BELL.replace("h q[0];", "input float[64] theta;");
    let error = failed(&simulate_task(&unsupported));
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("line 5"), "{error}");

    let error = failed(&json!({"verb": "convert", "from": "openfermion_qubit",
        "to": "qiskit_labels", "qubits": 2, "text": "1.0 [Z0] +\n0.5 [Z1] +\n0.25 [Q0]\n"}));
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("line 3"), "{error}");

    let dump = H2.replace("0.6746  1  1  1  1", "0.6746  1  1  9  1");
    let error = failed(&json!({"verb": "compile",
        "hamiltonian": {"format": "fcidump", "text": dump},
        "construction": {"kind": "walk"}}));
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("line 5"), "{error}");

    let error = failed(&json!({"verb": "convert", "from": "qir", "text": "define void @f() {\n"}));
    assert!(
        matches!(error.code(), "INVALID_INPUT" | "UNSUPPORTED"),
        "{error}"
    );

    // The failure is reported under the id the request has, and that id does
    // not depend on whether the source parsed.
    let response = run(&simulate_task(&circuit));
    assert_eq!(response.data, None);
    assert_eq!(response.exit_code(), 2);
    assert_eq!(
        response.identity["task"]["circuit"]["text"]["bytes"],
        circuit.len()
    );
}

#[test]
fn the_backends_refuse_what_they_cannot_hold_in_their_own_words() {
    // A T gate on the stabilizer backend.
    let with_t = BELL.replace("h q[0];", "h q[0];\nt q[0];");
    let mut task = simulate_task(&with_t);
    task["backend"] = json!("stabilizer");
    let error = failed(&task);
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("Clifford"), "{error}");

    // One qubit past each dense ceiling, refused before anything is allocated.
    let wide = |qubits: usize, gate: &str| {
        format!("OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[{qubits}] q;\n{gate} q[0];\n")
    };
    let over = qemicore_sim::statevector::MAX_QUBITS + 1;
    let mut task = simulate_task(&wide(over, "h"));
    task["backend"] = json!("statevector");
    let error = failed(&task);
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(
        error.to_string().contains(&over.to_string())
            || error
                .to_string()
                .contains(&qemicore_sim::statevector::MAX_QUBITS.to_string()),
        "{error}"
    );

    // Past the circuit's own ceiling the reader refuses, at the declaration.
    let error = failed(&simulate_task(&wide(
        qemicore_qir::circuit::MAX_QUBITS + 1,
        "h",
    )));
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");

    // Auto does not choose an approximate backend: wide and not Clifford is
    // refused, and names the backend that would take it.
    let error = failed(&simulate_task(&wide(over, "t")));
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("backend: mps"), "{error}");

    // A rotation that is not a multiple of pi/4 is no logical program.
    let mut task = simulate_task(&BELL.replace("h q[0];", "rz(0.3) q[0];"));
    task["backend"] = json!("logical");
    let error = failed(&task);
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("rz"), "{error}");

    // The matrix-product bond cap has a ceiling, and it is that module's.
    let mut task = simulate_task(BELL);
    task["backend"] = json!("mps");
    task["mps"] = json!({"max_bond": qemicore_sim::mps::MAX_BOND + 1});
    assert_eq!(failed(&task).code(), "UNSUPPORTED");
    task["mps"] = json!({"max_bond": 0});
    assert_eq!(failed(&task).code(), "INVALID_INPUT");

    // Requests about the final state that the circuit cannot answer.
    let mut task = simulate_task(BELL);
    task["shots"] = json!(4);
    task["sample_qubits"] = json!([0, 2]);
    assert!(failed(&task).to_string().contains("qubit 2"));
    task["sample_qubits"] = json!([1, 1]);
    assert!(failed(&task).to_string().contains("twice"));
    let mut task = simulate_task(BELL);
    task["observables"] = json!([{"name": "wide", "operator":
        {"format": "qiskit_labels", "qubits": 3, "text": "1.0 * ZZZ\n"}}]);
    assert!(failed(&task).to_string().contains("3 qubits"));
}

#[test]
fn the_constructions_refuse_their_own_ceilings() {
    let compile = |construction: Value| {
        json!({"verb": "compile", "hamiltonian": {"format": "fcidump", "text": H2},
            "construction": construction})
    };
    for (construction, code, part) in [
        (
            json!({"kind": "trotter", "time": 1.0, "order": 3}),
            "INVALID_INPUT",
            "order 3",
        ),
        (
            json!({"kind": "trotter", "time": 1.0,
                "order": qemicore_qir::trotter::MAX_ORDER + 2}),
            "INVALID_INPUT",
            "order",
        ),
        (
            json!({"kind": "trotter", "time": 1.0, "steps": 0}),
            "INVALID_INPUT",
            "step",
        ),
        (
            json!({"kind": "qpe", "bits": 0, "over": {"kind": "walk"}}),
            "INVALID_INPUT",
            "at least one bit",
        ),
        (
            json!({"kind": "qpe", "bits": qemicore_qir::fourier::MAX_BITS + 1,
                "over": {"kind": "walk"}}),
            "UNSUPPORTED",
            "phase register",
        ),
        // 2^24 - 1 controlled walks: past the gate ceiling of a lowering.
        (
            json!({"kind": "qpe", "bits": 24, "over": {"kind": "walk"}}),
            "UNSUPPORTED",
            "",
        ),
    ] {
        let error = failed(&compile(construction));
        assert_eq!(error.code(), code, "{error}");
        assert!(error.to_string().contains(part), "{part}: {error}");
    }

    let prep = |amplitudes: Value| {
        json!({"verb": "compile",
            "construction": {"kind": "state_prep", "amplitudes": amplitudes}})
    };
    assert!(
        failed(&prep(json!([1.0, 0.0, 0.0])))
            .to_string()
            .contains("power of two")
    );
    // A state is refused, never rescaled.
    assert!(
        failed(&prep(json!([1.0, 1.0])))
            .to_string()
            .contains("not rescaled")
    );

    let with_state = |state: Value| {
        let mut task = compile(json!({"kind": "trotter", "time": 0.1}));
        task["initial_state"] = json!({"system": state});
        task
    };
    for (state, part) in [
        (json!({"basis": "110"}), "4 system qubits"),
        (json!({"basis": "11x0"}), "4 system qubits"),
        (json!({"amplitudes": [1.0, 0.0]}), "system register has 4"),
    ] {
        let error = failed(&with_state(state));
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(error.to_string().contains(part), "{part}: {error}");
    }
}

#[test]
fn a_deck_with_unmapped_keywords_fails_with_its_translation_unless_accepted() {
    let task = json!({"verb": "convert", "from": "gaussian_input", "text": DECK});
    let response = run(&task);
    assert_eq!(response.status, Status::Fail);
    assert_eq!(response.exit_code(), 3);
    let error = response.error.clone().expect("refused");
    assert_eq!(error.code(), "UNSUPPORTED");
    let Some(Data::Convert(data)) = &response.data else {
        panic!("the translation is kept beside the refusal: {response:?}")
    };
    let job = data.job.as_ref().expect("a job");
    assert_eq!(job.unmapped, ["SCF=Tight", "EmpiricalDispersion=GD3BJ"]);
    for keyword in &job.unmapped {
        assert!(error.to_string().contains(keyword.as_str()), "{error}");
    }
    assert!(error.to_string().contains("accept_unmapped"), "{error}");
    // The names are the deck's and nothing was translated into this engine's.
    assert_eq!(
        (job.program, job.task),
        ("gaussian", "optimize_then_frequencies")
    );
    assert_eq!(job.method.as_deref(), Some("b3lyp"));
    assert_eq!(job.basis.as_deref(), Some("6-31g(d)"));
    assert_eq!(job.molecule.atoms.len(), 3);

    let mut accepted = task.clone();
    accepted["accept_unmapped"] = json!(true);
    let accepted = run(&accepted);
    assert_eq!(accepted.status, Status::Ok);
    assert_eq!(accepted.exit_code(), 0);
    // Accepting is part of the request: the same deck, another id, same data.
    assert_ne!(accepted.content_hash, response.content_hash);
    assert_eq!(accepted.data, response.data);

    // A deck that is understood whole needs no flag.
    let clean = DECK
        .replace(" SCF=Tight", "")
        .replace(" EmpiricalDispersion=GD3BJ", "");
    assert_ne!(clean, DECK);
    let response = run(&json!({"verb": "convert", "from": "gaussian_input", "text": clean}));
    assert_eq!(response.status, Status::Ok, "{:?}", response.error);
}

#[test]
fn the_walk_exports_to_both_formats() {
    // The walk lowers to `cy` among others, which the QIR base profile's
    // instruction set has no spelling for. The writer now emits it as an
    // exact native sequence; until 2026-10-29 it was refused and the request
    // failed with exit 3 (the refusal path itself is unchanged: an export the
    // writer cannot hold still fails the request and keeps the circuit).
    let task = json!({"verb": "compile", "hamiltonian": {"format": "fcidump", "text": H2},
        "construction": {"kind": "walk"}, "export": ["qasm3", "qir"]});
    let response = run(&task);
    let Some(Data::Compile(data)) = &response.data else {
        panic!("no data: {response:?}")
    };
    assert!(data.exports.qasm3.is_some());
    assert!(data.exports.qir.is_some(), "{:?}", data.exports.qir_refusal);
    assert_eq!(data.exports.qir_refusal, None);
    assert_eq!(response.status, Status::Ok);
    // Verbatim: what the document reports is what the writer returns.
    let circuit = qemicore_interop::qasm3::run(&Ctx::new(), data.exports.qasm3.as_ref().unwrap())
        .expect("reads back");
    assert_eq!(
        qemicore_interop::qir_llvm::export(&circuit).ok(),
        data.exports.qir
    );
}

#[test]
fn cancellation_and_the_memory_budget_are_the_contexts() {
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    let text = request(&simulate_task(BELL));
    assert!(matches!(
        execute_json(&ctx, &text),
        Err(QError::Cancelled { .. })
    ));

    // 2^20 amplitudes are 16 MiB; a 1 MiB budget refuses them by size.
    let wide = "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[20] q;\nt q[0];\n";
    let small = Ctx::new().with_memory_limit(1 << 20);
    let execution = execute_json(&small, &request(&simulate_task(wide))).expect("an identity");
    assert_eq!(execution.exit_code, 12);
    let document: Value = serde_json::from_str(&execution.document).unwrap();
    assert_eq!(document["error_code"], "MEM_EXCEEDED");
    assert_eq!(document["status"], "fail");
    assert_eq!(small.memory().used(), 0);

    // A document is admitted before it is parsed.
    let tiny = Ctx::new().with_memory_limit(16);
    assert!(matches!(
        execute_json(&tiny, &text),
        Err(QError::MemoryExceeded { .. })
    ));
    let oversized = " ".repeat(MAX_REQUEST_BYTES + 1);
    assert!(
        parse(&oversized)
            .unwrap_err()
            .to_string()
            .contains("documents stop")
    );
}

#[test]
fn the_capability_block_reads_its_ceilings_from_the_crates() {
    use qemicore_sim::{mps, stabilizer, statevector};
    let block = capabilities();
    assert_eq!(block["request_schema"], REQUEST_SCHEMA);
    assert_eq!(block["result_schema"], RESULT_SCHEMA);
    assert_eq!(
        block["verbs"],
        json!([
            "compile",
            "simulate",
            "convert",
            "prepare",
            "estimate",
            "solve",
            "cost",
            "embed",
            "import_results",
            "measurement_programs"
        ])
    );
    let backends = &block["simulate"]["backends"];
    assert_eq!(
        backends["statevector"]["max_qubits"],
        statevector::MAX_QUBITS
    );
    assert_eq!(backends["stabilizer"]["max_qubits"], stabilizer::MAX_QUBITS);
    assert_eq!(backends["mps"]["max_qubits"], mps::MAX_QUBITS);
    assert_eq!(backends["mps"]["max_bond"], mps::MAX_BOND);
    assert_eq!(backends["mps"]["default_max_bond"], mps::DEFAULT_MAX_BOND);
    assert_eq!(block["simulate"]["max_shots"], MAX_SHOTS);
    let compile = &block["compile"];
    assert_eq!(compile["max_gates"], qemicore_qir::program::MAX_GATES);
    assert_eq!(
        compile["max_circuit_qubits"],
        qemicore_qir::circuit::MAX_QUBITS
    );
    let constructions = compile["constructions"].as_object().expect("a map");
    // Every construction the request type has, and no other.
    let names: Vec<&str> = constructions.keys().map(String::as_str).collect();
    assert_eq!(
        names,
        ["block_encoding", "qpe", "state_prep", "trotter", "walk"]
    );
    assert_eq!(
        constructions["qpe"]["max_bits"],
        qemicore_qir::fourier::MAX_BITS
    );
    assert_eq!(
        constructions["state_prep"]["max_qubits"],
        qemicore_qir::state_prep::MAX_QUBITS
    );
    // Every conversion the block lists resolves, and one it does not list
    // does not.
    for entry in block["convert"]["conversions"].as_array().expect("a list") {
        for to in entry["to"].as_array().expect("targets") {
            let mut convert = Convert {
                from: serde_json::from_value(entry["from"].clone()).unwrap(),
                to: Some(serde_json::from_value(to.clone()).unwrap()),
                text: String::new(),
                qubits: None,
                core_energy: None,
                accept_unmapped: false,
                qir_version: None,
            };
            if convert.from.operator().is_some() && convert.from != Format::Fcidump {
                convert.qubits = Some(2);
            }
            resolve_convert(&mut convert).unwrap_or_else(|e| panic!("{entry}: {e}"));
        }
    }
    // The block is in the capability document, under its own key.
    let document = crate::capabilities_document().expect("assembles");
    assert_eq!(document["quantum"], block);
}
