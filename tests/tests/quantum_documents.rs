//! The quantum documents as documents: one request is one id and one result,
//! byte for byte, on every run and at every thread count, and a failure is a
//! result that says so (`qemicore::workflow::quantum::execute_json`).

use std::fmt::Write as _;

use qemicore::common::ctx::Ctx;
use qemicore::workflow::quantum::{self, REQUEST_SCHEMA, RESULT_SCHEMA};
use serde_json::{Value, json};

const H2: &str = include_str!("../../crates/qemicore-interop/tests/fixtures/h2_sto3g.fcidump");
const DECK: &str = include_str!("../../crates/qemicore-interop/tests/fixtures/water_b3lyp.inp");
const LOG: &str = include_str!("../../crates/qemicore-interop/tests/fixtures/water_opt_freq.out");

fn request(task: &Value) -> String {
    json!({"schema": REQUEST_SCHEMA, "task": task}).to_string()
}

fn document(task: &Value) -> (Value, i32) {
    let execution = quantum::execute_json(&Ctx::new(), &request(task)).expect("an identity");
    let parsed: Value = serde_json::from_str(&execution.document).expect("JSON");
    assert_eq!(parsed["schema"], RESULT_SCHEMA);
    (parsed, execution.exit_code)
}

/// Eighteen qubits — past the statevector backend's parallel threshold of
/// seventeen, so the rayon path is the one under test — with rotations,
/// entanglers, a mid-circuit measurement, a conditioned gate and a reset.
fn wide_circuit() -> String {
    let qubits = 18;
    assert!(qubits > qemicore::sim::statevector::PARALLEL_THRESHOLD_QUBITS);
    let mut text =
        format!("OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[{qubits}] q;\nbit[3] c;\n");
    for j in 0..qubits {
        #[allow(clippy::cast_precision_loss, reason = "a small loop index")]
        let angle = 0.21 + 0.13 * j as f64;
        let _ = writeln!(
            text,
            "h q[{j}];\nrz({angle}) q[{j}];\nry({}) q[{j}];",
            angle * 0.7
        );
    }
    for j in 0..qubits - 1 {
        let _ = writeln!(text, "cx q[{j}], q[{}];", j + 1);
    }
    // A second entangling layer the other way round: one ladder from a
    // product state needs a bond of only two.
    for j in (0..qubits - 1).rev() {
        #[allow(clippy::cast_precision_loss, reason = "a small loop index")]
        let angle = 0.37 + 0.11 * j as f64;
        let _ = writeln!(text, "ry({angle}) q[{j}];\ncx q[{}], q[{j}];", j + 1);
    }
    text.push_str("c[0] = measure q[3];\nif (c[0] == 1) { x q[4]; }\nreset q[5];\n");
    for j in 0..qubits {
        let _ = writeln!(text, "t q[{j}];\nh q[{j}];");
    }
    text.push_str("c[1] = measure q[16];\nc[2] = measure q[0];\n");
    text
}

fn requests() -> Vec<(&'static str, Value)> {
    let wide = wide_circuit();
    let clifford = wide
        .lines()
        .filter(|line| {
            !line.starts_with("rz") && !line.starts_with("ry") && !line.starts_with("t ")
        })
        .collect::<Vec<_>>()
        .join("\n");
    let labels = format!("0.5 * {}Z\n-1.25 * Z{}\n", "I".repeat(17), "X".repeat(17));
    let observables = json!([{"name": "mixed", "operator":
        {"format": "qiskit_labels", "qubits": 18, "text": labels}}]);
    vec![
        (
            "statevector",
            json!({"verb": "simulate", "circuit": {"format": "qasm3", "text": wide},
                "backend": "statevector", "seed": 9, "shots": 300,
                "sample_qubits": [16, 0, 8, 9], "observables": observables}),
        ),
        (
            "stabilizer",
            json!({"verb": "simulate", "circuit": {"format": "qasm3", "text": clifford},
                "seed": 9, "shots": 40, "observables": observables}),
        ),
        (
            "mps",
            json!({"verb": "simulate", "circuit": {"format": "qasm3", "text": wide},
                "backend": "mps", "mps": {"max_bond": 2}, "seed": 9, "shots": 50,
                "observables": observables}),
        ),
        (
            "compile",
            json!({"verb": "compile", "hamiltonian": {"format": "fcidump", "text": H2},
                "construction": {"kind": "qpe", "bits": 3, "over": {"kind": "walk"}},
                "initial_state": {"system": {"basis": "1100"}},
                "export": ["qasm3", "qir"]}),
        ),
        (
            "convert",
            json!({"verb": "convert", "from": "fcidump", "to": "openfermion_qubit",
                "text": H2}),
        ),
    ]
}

/// **One request, one result, at 1, 2 and 8 threads and on a second run.**
/// The documents are compared as bytes, so a float that differs in its last
/// place, a count in another order or a field that depends on the machine
/// fails here.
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
            documents.push(execution.document);
        }
        for other in &documents[1..] {
            assert!(
                *other == documents[0],
                "{name}: the result depends on the run"
            );
        }
        // And the result names nothing of the run: no time, no path, no host.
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
        assert_eq!(
            parsed["content_hash"].as_str().map(str::len),
            Some(64),
            "{name}"
        );
    }
}

/// The statevector case of the list above did measure, sample and evaluate —
/// the bytes compared there are not those of an empty result.
#[test]
fn the_compared_results_hold_what_was_asked_for() {
    let all = requests();
    let (statevector, code) = document(&all[0].1);
    assert_eq!((code, &statevector["status"]), (0, &json!("ok")));
    let data = &statevector["data"];
    assert_eq!(data["backend"], "statevector");
    assert_eq!(
        (&data["measurements"], &data["resets"]),
        (&json!(3), &json!(1))
    );
    assert_eq!(data["classical_bits"].as_str().map(str::len), Some(3));
    let counts = data["samples"]["counts"].as_array().expect("counts");
    assert_eq!(data["samples"]["qubits"], json!([16, 0, 8, 9]));
    // Both measured qubits were sampled after they collapsed: every shot
    // reads them as the classical register did (bits 1 and 2 of it).
    let register = data["classical_bits"].as_str().unwrap().as_bytes();
    let mut total = 0;
    let mut previous = u64::MAX;
    for entry in counts {
        let bits = entry["bits"].as_str().unwrap().as_bytes();
        assert_eq!((bits[0], bits[1]), (register[1], register[2]), "{entry}");
        let count = entry["count"].as_u64().unwrap();
        // Most frequent first.
        assert!(count <= previous);
        previous = count;
        total += count;
    }
    assert_eq!(total, 300);
    assert!(data["expectations"][0]["value"].as_f64().unwrap().abs() <= 1.75);

    let (stabilizer, _) = document(&all[1].1);
    assert_eq!(stabilizer["data"]["backend"], "stabilizer");
    assert_eq!(stabilizer["data"]["requested"], "auto");
    let (mps, _) = document(&all[2].1);
    assert!(mps["data"]["truncation"]["truncations"].as_u64().unwrap() > 0);
    assert_eq!(mps["data"]["truncation"]["bounds_apply"], false);

    // The compile case asks for QIR of QPE over the walk, whose `cy` gates
    // the base profile spells as an exact native sequence (refused, with
    // exit 3, until 2026-10-29): both exports are there.
    let (compile, code) = document(&all[3].1);
    assert_eq!((code, &compile["status"]), (0, &json!("ok")));
    assert!(compile["data"]["exports"]["qir"].is_string());
    assert!(
        compile["data"]["exports"]["qasm3"]
            .as_str()
            .unwrap()
            .contains("qubit[")
    );
    assert_eq!(compile["data"]["clbits"], 3);
}

/// The id is the request's: the same with a default spelled out, another
/// with another seed, and a different seed reads differently.
#[test]
fn the_id_follows_the_request() {
    let task = requests().remove(0).1;
    let (first, _) = document(&task);
    let mut spelled = task.clone();
    spelled["mps"] = Value::Null;
    assert_eq!(document(&spelled).0["content_hash"], first["content_hash"]);
    assert_eq!(document(&spelled).0, first);

    let mut seeds = std::collections::BTreeSet::new();
    let mut ids = std::collections::BTreeSet::new();
    for seed in 0..8 {
        let mut seeded = task.clone();
        seeded["seed"] = json!(seed);
        let (result, _) = document(&seeded);
        ids.insert(result["content_hash"].as_str().unwrap().to_owned());
        seeds.insert(
            result["data"]["classical_bits"]
                .as_str()
                .unwrap()
                .to_owned(),
        );
        assert_eq!(result["data"]["seed"], seed);
        assert_eq!(result["identity"]["task"]["seed"], seed);
    }
    assert_eq!(ids.len(), 8);
    // Three measured bits over eight seeds: more than one register is read.
    assert!(seeds.len() > 1, "{seeds:?}");
}

/// Refusals as documents: the status, the stable code and the exit code a
/// pipeline branches on, with the id the request has.
#[test]
fn a_failure_is_a_result_with_the_error_and_the_exit_code() {
    let bell = "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nh q[0];\ncx q[0], q[1];\n";
    let simulate = |text: &str, extra: Value| {
        let mut task = json!({"verb": "simulate", "circuit": {"format": "qasm3", "text": text}});
        for (key, value) in extra.as_object().unwrap() {
            task[key] = value.clone();
        }
        task
    };
    let with_t = format!("{bell}t q[1];\n");
    let wide = "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[40] q;\nt q[0];\n";
    for (task, code, exit, part) in [
        // Non-Clifford on the stabilizer backend.
        (
            simulate(&with_t, json!({"backend": "stabilizer"})),
            "UNSUPPORTED",
            3,
            "Clifford",
        ),
        // Past the dense ceiling, by name and when chosen automatically.
        (
            simulate(wide, json!({"backend": "statevector"})),
            "UNSUPPORTED",
            3,
            "40",
        ),
        (simulate(wide, json!({})), "UNSUPPORTED", 3, "backend: mps"),
        // Malformed text, with the reader's line.
        (
            simulate(&format!("{bell}cx q[0];\n"), json!({})),
            "INVALID_INPUT",
            2,
            "line 6",
        ),
        (
            simulate(&format!("{bell}input float[64] theta;\n"), json!({})),
            "UNSUPPORTED",
            3,
            "line 6",
        ),
        (
            json!({"verb": "convert", "from": "fcidump", "to": "qiskit_labels",
                "text": H2.replace("&END", "UHF=.TRUE.,\n &END")}),
            "UNSUPPORTED",
            3,
            "UHF",
        ),
        (
            json!({"verb": "compile",
                "hamiltonian": {"format": "openfermion_qubit", "qubits": 2,
                    "text": "1.0 [Z0] +\n1.0 [Z5]\n"},
                "construction": {"kind": "walk"}}),
            "INVALID_INPUT",
            2,
            "line 2",
        ),
        // A Hamiltonian that is not Hermitian has no block encoding.
        (
            json!({"verb": "compile",
                "hamiltonian": {"format": "openfermion_qubit", "qubits": 1, "text": "1j [Z0]\n"},
                "construction": {"kind": "block_encoding"}}),
            "UNSUPPORTED",
            3,
            "not Hermitian",
        ),
    ] {
        let (result, got) = document(&task);
        assert_eq!(result["status"], "fail", "{result}");
        assert_eq!(result["error_code"], code, "{}", result["error"]);
        assert_eq!(got, exit, "{}", result["error"]);
        assert!(result["data"].is_null());
        assert_eq!(result["content_hash"].as_str().map(str::len), Some(64));
        let error = result["error"].to_string();
        assert!(error.contains(part), "{part}: {error}");
    }

    // Before an identity exists there is no document: the error is returned.
    for text in [
        "not json".to_owned(),
        request(
            &json!({"verb": "simulate", "circuit": {"format": "qasm3", "text": bell},
            "backend": "gpu"}),
        ),
        request(&json!({"verb": "convert", "from": "orca_input", "to": "qasm3", "text": ""})),
    ] {
        assert!(quantum::execute_json(&Ctx::new(), &text).is_err(), "{text}");
    }
}

/// An ORCA deck and an ORCA output through the convert verb: the unmapped
/// keywords stop the request unless accepted, and the log is read into the
/// record its fields are named in.
#[test]
fn decks_and_logs_become_documents() {
    let task = json!({"verb": "convert", "from": "orca_input", "text": DECK});
    let (refused, code) = document(&task);
    // The deck asks for tight convergence, a dispersion correction and a
    // density-fitting scheme, and carries an %scf block: none is translated.
    let unmapped = refused["data"]["job"]["unmapped"]
        .as_array()
        .expect("a list");
    assert!(unmapped.len() >= 4, "{unmapped:?}");
    assert_eq!((code, &refused["error_code"]), (3, &json!("UNSUPPORTED")));
    for keyword in unmapped {
        let keyword = keyword.as_str().expect("a keyword");
        let first = keyword.lines().next().unwrap_or_default();
        assert!(
            refused["error"]["what"].as_str().unwrap().contains(first),
            "{keyword}"
        );
    }
    let mut accepted = task.clone();
    accepted["accept_unmapped"] = json!(true);
    let (accepted, code) = document(&accepted);
    assert_eq!((code, &accepted["status"]), (0, &json!("ok")));
    assert_eq!(accepted["data"], refused["data"]);
    let job = &refused["data"]["job"];
    assert_eq!(
        (&job["program"], &job["to"]),
        (&json!("orca"), &Value::Null)
    );
    assert_eq!(job["molecule"]["atoms"].as_array().map(Vec::len), Some(3));
    assert_eq!(refused["data"]["to"], "foreign_job");
    // No JobSpec: the method is the deck's word for it, not this engine's.
    assert_eq!(job["method"], "b3lyp");
    assert!(
        refused["data"]["convention"]
            .as_str()
            .unwrap()
            .contains("no JobSpec")
    );

    let (log, code) = document(&json!({"verb": "convert", "from": "orca_log", "text": LOG}));
    assert_eq!((code, &log["status"]), (0, &json!("ok")));
    let record = &log["data"]["log"];
    assert_eq!(
        (&record["program"], &log["data"]["to"]),
        (&json!("orca"), &json!("log_record"))
    );
    assert_eq!(record["normal_termination"], true);
    assert!(record["scf_energy"].as_f64().expect("an energy") < -70.0);
    assert_eq!(record["geometry"].as_array().map(Vec::len), Some(3));
    // The field a Gaussian log has and an ORCA output does not is null.
    assert!(record["scf_method"].is_null() && record["job_steps"].is_null());
}

/// A three-qubit unitary with off-grid rotations: entangled, not Clifford.
const ROTATED: &str = "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[3] q;\nh q[0];\nrz(0.3) q[0];\ncx q[0], q[1];\nry(0.7) q[2];\ncx q[1], q[2];\nrx(1.1) q[1];\n";

/// **The tensor-network backend is `tensornet::run`.** The amplitudes, the
/// whole state and an observable's expectation value of a three-qubit
/// circuit are the library's to the bit, the cost is reported, and all three
/// agree with the statevector backend — an independent simulator — to
/// rounding.
#[test]
fn the_tensornet_backend_is_the_library_contraction() {
    use qemicore::sim::tensornet;
    let labels = "1.0 * IZZ\n0.5 * XIX\n";
    let observable = json!([{"name": "o", "operator":
        {"format": "qiskit_labels", "qubits": 3, "text": labels}}]);
    let task = json!({"verb": "simulate", "circuit": {"format": "qasm3", "text": ROTATED},
        "backend": "tensornet",
        "tensornet": {"amplitudes": ["000", "110"], "state": true},
        "observables": observable});
    let (result, code) = document(&task);
    assert_eq!((code, &result["status"]), (0, &json!("ok")), "{result}");
    let data = &result["data"];
    assert_eq!(data["backend"], "tensornet");
    assert_eq!(result["identity"]["task"]["tensornet"]["max_rank"], 30);

    let ctx = Ctx::new();
    let circuit = qemicore_interop::qasm3::run(&ctx, ROTATED).expect("circuit");
    let sum = qemicore_interop::operator_text::run(
        &ctx,
        labels,
        qemicore_interop::operator_text::Dialect::QiskitLabels,
        3,
    )
    .expect("operator");
    let options = tensornet::Options::default();
    let direct = tensornet::run(
        &ctx,
        &circuit,
        &tensornet::Request {
            basis_states: vec![vec![false, false, false], vec![true, true, false]],
            state: true,
            observable: None,
        },
        &options,
    )
    .expect("contraction");
    let measured = tensornet::run(
        &ctx,
        &circuit,
        &tensornet::Request {
            observable: Some(sum),
            ..tensornet::Request::default()
        },
        &options,
    )
    .expect("expectation");
    let tensornet = &data["tensornet"];
    for (entry, z) in tensornet["amplitudes"]
        .as_array()
        .expect("amplitudes")
        .iter()
        .zip(&direct.amplitudes)
    {
        assert_eq!(entry["re"].as_f64().unwrap().to_bits(), z.re.to_bits());
        assert_eq!(entry["im"].as_f64().unwrap().to_bits(), z.im.to_bits());
    }
    let state = tensornet["state"].as_array().expect("state");
    let library_state = direct.state.as_ref().expect("library state");
    assert_eq!(state.len(), 8);
    for (pair, z) in state.iter().zip(library_state) {
        assert_eq!(pair[0].as_f64().unwrap().to_bits(), z.re.to_bits());
        assert_eq!(pair[1].as_f64().unwrap().to_bits(), z.im.to_bits());
    }
    let value = data["expectations"][0]["value"].as_f64().unwrap();
    let library_value = measured.expectation.expect("library expectation").re;
    assert_eq!(value.to_bits(), library_value.to_bits());
    let cost = direct.cost.combine(measured.cost);
    assert_eq!(tensornet["cost"]["steps"], json!(cost.steps));
    assert_eq!(tensornet["cost"]["largest_rank"], json!(cost.largest_rank));
    assert_eq!(
        tensornet["cost"]["multiply_adds"],
        json!(cost.multiply_adds)
    );

    // The statevector backend, by another route.
    let mut exact = task.clone();
    exact["backend"] = json!("statevector");
    exact.as_object_mut().unwrap().remove("tensornet");
    let (reference, _) = document(&exact);
    let other = reference["data"]["expectations"][0]["value"]
        .as_f64()
        .unwrap();
    println!("tensornet <O> = {value:.15}, statevector {other:.15}");
    assert!((value - other).abs() < 1e-12);
}

/// **Rotation synthesis on the logical backend is the library's**, and adds
/// the count, the error bound and each rotation to the trace; without it the
/// same circuit is refused by name, and the options are refused on any other
/// backend and shots on the tensor-network one.
#[test]
fn rotation_synthesis_reaches_the_logical_trace() {
    use qemicore::sim::{logical, synthesis};
    let circuit_text =
        "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[1] q;\nh q[0];\nrz(0.3) q[0];\n";
    let task = json!({"verb": "simulate", "circuit": {"format": "qasm3", "text": circuit_text},
        "backend": "logical", "synthesis": {"epsilon": 0.05}});
    let (result, code) = document(&task);
    assert_eq!((code, &result["status"]), (0, &json!("ok")), "{result}");
    assert_eq!(
        result["identity"]["task"]["synthesis"]["max_t_count"],
        json!(synthesis::DEFAULT_MAX_T_COUNT)
    );
    let ctx = Ctx::new();
    let circuit = qemicore_interop::qasm3::run(&ctx, circuit_text).expect("circuit");
    let out = logical::run(
        &ctx,
        &circuit,
        &logical::Options {
            seed: Some(0),
            synthesis: Some(synthesis::Options::new(0.05)),
            ..logical::Options::default()
        },
    )
    .expect("logical run");
    let trace = &result["data"]["logical"];
    assert_eq!(
        trace["rotations_synthesised"],
        json!(out.trace.rotations_synthesised)
    );
    assert_eq!(trace["rotations_synthesised"], json!(1));
    assert_eq!(
        trace["synthesis_error_bound"].as_f64().unwrap().to_bits(),
        out.trace.synthesis_error_bound.to_bits()
    );
    assert!(out.trace.synthesis_error_bound <= 0.05);
    assert_eq!(trace["t_count"], json!(out.trace.t_count));
    let listed = trace["synthesised"].as_array().expect("the rotations");
    assert_eq!(listed.len(), out.synthesised.len());
    assert_eq!(listed[0]["t_count"], json!(out.synthesised[0].t_count));
    assert_eq!(
        listed[0]["error"].as_f64().unwrap().to_bits(),
        out.synthesised[0].error.to_bits()
    );

    let mut bare = task.clone();
    bare.as_object_mut().unwrap().remove("synthesis");
    let (refused, code) = document(&bare);
    assert_ne!(code, 0);
    assert_eq!(refused["status"], "fail");
    // A request without synthesis writes none of its members.
    assert!(refused["identity"]["task"].get("synthesis").is_none());

    for (extra, field) in [
        (
            json!({"backend": "statevector", "synthesis": {"epsilon": 0.05}}),
            "simulate.synthesis",
        ),
        (
            json!({"backend": "tensornet", "tensornet": {"state": true}, "shots": 4}),
            "simulate.shots",
        ),
        (json!({"backend": "tensornet"}), "simulate.tensornet"),
        (
            json!({"backend": "mps", "tensornet": {"state": true}}),
            "simulate.tensornet",
        ),
    ] {
        let mut task =
            json!({"verb": "simulate", "circuit": {"format": "qasm3", "text": circuit_text}});
        for (key, value) in extra.as_object().unwrap() {
            task[key] = value.clone();
        }
        let error = quantum::execute_json(&Ctx::new(), &request(&task)).expect_err(field);
        assert!(error.to_string().contains(field), "{field}: {error}");
    }
}

/// **The tensor-network request is priced before it is contracted.** The
/// result's `planned` cost is `tensornet::plan` of the amplitudes and the
/// state combined with `tensornet::plan_expectation` of each Pauli string of
/// the observable, found without contracting; it equals the cost the
/// contractions reported. A request whose priced peak exceeds the budget is a
/// failed result naming the memory, with nothing held.
#[test]
fn the_tensornet_request_is_priced_before_it_is_contracted() {
    use qemicore::sim::tensornet;
    let labels = "1.0 * IZZ\n0.5 * XIX\n";
    let task = json!({"verb": "simulate", "circuit": {"format": "qasm3", "text": ROTATED},
        "backend": "tensornet",
        "tensornet": {"amplitudes": ["000", "110"], "state": true},
        "observables": [{"name": "o", "operator":
            {"format": "qiskit_labels", "qubits": 3, "text": labels}}]});
    let (result, code) = document(&task);
    assert_eq!((code, &result["status"]), (0, &json!("ok")), "{result}");
    let doc = &result["data"]["tensornet"];
    assert_eq!(doc["planned"], doc["cost"], "{doc}");

    let ctx = Ctx::new();
    let circuit = qemicore_interop::qasm3::run(&ctx, ROTATED).expect("circuit");
    let sum = qemicore_interop::operator_text::run(
        &ctx,
        labels,
        qemicore_interop::operator_text::Dialect::QiskitLabels,
        3,
    )
    .expect("operator");
    let options = tensornet::Options::default();
    let mut price = tensornet::plan(
        &ctx,
        &circuit,
        &tensornet::Request {
            basis_states: vec![vec![false, false, false], vec![true, true, false]],
            state: true,
            observable: None,
        },
        &options,
    )
    .expect("plan");
    for (string, _) in sum.terms() {
        price = price
            .combine(tensornet::plan_expectation(&ctx, &circuit, string, &options).expect("plan"));
    }
    assert_eq!(ctx.memory().used(), 0, "a plan reserves nothing");
    assert_eq!(doc["planned"]["tensors"], json!(price.tensors));
    assert_eq!(doc["planned"]["steps"], json!(price.steps));
    assert_eq!(doc["planned"]["largest_rank"], json!(price.largest_rank));
    assert_eq!(doc["planned"]["multiply_adds"], json!(price.multiply_adds));
    assert_eq!(doc["planned"]["peak_bytes"], json!(price.peak_bytes));

    // Sixteen qubits of |+⟩ with the state open: the price exceeds a 1 MiB
    // budget, and the request fails on it.
    let mut text = "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[16] q;\n".to_owned();
    for q in 0..16 {
        let _ = writeln!(text, "h q[{q}];");
    }
    let wide = json!({"verb": "simulate", "circuit": {"format": "qasm3", "text": text},
        "backend": "tensornet", "tensornet": {"state": true}});
    let small = Ctx::new().with_memory_limit(1 << 20);
    let execution = quantum::execute_json(&small, &request(&wide)).expect("an identity");
    let refused: Value = serde_json::from_str(&execution.document).expect("JSON");
    assert_eq!(refused["status"], "fail", "{refused}");
    assert_eq!(
        refused["error_code"], "MEM_EXCEEDED",
        "{}",
        refused["error"]
    );
    assert_eq!(small.memory().used(), 0);
}

/// **Synthesis in the compile verb is the library's lowering.** A product
/// formula of a two-qubit operator has off-grid rotations: without
/// `synthesis` its logical trace is refused by name; with it, the trace is
/// `logical::lower_synthesising_traced` of the final circuit — read back
/// from the result's own OpenQASM export — field for field, every
/// synthesised rotation within `epsilon`. A compile request without
/// synthesis writes none of its members into its identity.
#[test]
fn synthesis_in_the_compile_verb_is_the_library_lowering() {
    use qemicore::sim::{logical, synthesis};
    let task = |synthesis: Option<Value>| {
        let mut task = json!({"verb": "compile",
            "hamiltonian": {"format": "qiskit_labels", "qubits": 2,
                "text": "0.3 * ZZ\n0.2 * XI\n"},
            "construction": {"kind": "trotter", "time": 1.0, "order": 1, "steps": 1},
            "export": ["qasm3"]});
        if let Some(value) = synthesis {
            task["synthesis"] = value;
        }
        task
    };
    let (bare, code) = document(&task(None));
    assert_eq!(code, 0, "{bare}");
    assert!(bare["identity"]["task"].get("synthesis").is_none());
    assert!(bare["data"]["logical"]["trace"].is_null());
    let refusal = bare["data"]["logical"]["refusal"].to_string();
    assert!(refusal.contains("UNSUPPORTED"), "{refusal}");

    let (result, code) = document(&task(Some(json!({"epsilon": 0.05}))));
    assert_eq!(code, 0, "{result}");
    assert_eq!(
        result["identity"]["task"]["synthesis"]["max_t_count"],
        json!(synthesis::DEFAULT_MAX_T_COUNT)
    );
    let ctx = Ctx::new();
    let text = result["data"]["exports"]["qasm3"]
        .as_str()
        .expect("the OpenQASM export");
    let circuit = qemicore_interop::qasm3::run(&ctx, text).expect("circuit");
    let (lowered, trace) = logical::lower_synthesising_traced(
        &ctx,
        &circuit,
        logical::ANGLE_TOLERANCE,
        &synthesis::Options::new(0.05),
    )
    .expect("synthesis");
    let doc = &result["data"]["logical"]["trace"];
    assert!(result["data"]["logical"]["refusal"].is_null());
    assert_eq!(doc["t_count"], json!(trace.t_count));
    assert_eq!(doc["clifford_count"], json!(trace.clifford_count));
    assert_eq!(doc["t_depth"], json!(trace.t_depth));
    assert_eq!(
        doc["rotations_synthesised"],
        json!(trace.rotations_synthesised)
    );
    assert!(trace.rotations_synthesised > 0);
    assert_eq!(
        doc["synthesis_error_bound"].as_f64().unwrap().to_bits(),
        trace.synthesis_error_bound.to_bits()
    );
    let listed = doc["synthesised"].as_array().expect("the rotations");
    assert_eq!(listed.len(), lowered.synthesised.len());
    for (entry, rotation) in listed.iter().zip(&lowered.synthesised) {
        assert_eq!(entry["position"], json!(rotation.position));
        assert_eq!(entry["t_count"], json!(rotation.t_count));
        assert!(rotation.error <= 0.05);
        assert_eq!(
            entry["error"].as_f64().unwrap().to_bits(),
            rotation.error.to_bits()
        );
    }
    // Options the search cannot take are refused before an identity.
    let error = quantum::execute_json(&Ctx::new(), &request(&task(Some(json!({"epsilon": 0.0})))))
        .expect_err("epsilon");
    assert!(error.to_string().contains("epsilon"), "{error}");
}
