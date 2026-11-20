//! `qemicore serve`: the engine's operations over MCP on stdin and stdout.
//! One session exercises the handshake, the tool list, every tool, a
//! refusal as a failed document with remediations, the session's job
//! ceiling, and an unknown method — and the process exits cleanly at EOF.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use serde_json::{Value, json};

fn binary() -> Option<PathBuf> {
    let mut dir = std::env::current_exe().ok()?;
    dir.pop();
    dir.pop();
    let path = dir.join(format!("qemicore{}", std::env::consts::EXE_SUFFIX));
    path.is_file().then_some(path)
}

const H2: &str = "H 0 0 0\nH 0 0 0.74\n";

fn request(id: u64, method: &str, params: &Value) -> String {
    json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}).to_string()
}

fn structured(response: &Value) -> &Value {
    &response["result"]["structuredContent"]
}

#[test]
fn a_session_over_stdio() {
    let Some(bin) = binary() else { return };
    let job = json!({"mol": {"geom": H2}, "method": {"method": "HF", "basis": "STO-3G"}});
    let unreachable = json!({"mol": {"geom": H2}, "task": {"target": "1 kcal/mol"}});
    let script = [
        request(1, "initialize", &json!({"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}})),
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"}).to_string(),
        request(2, "tools/list", &json!({})),
        request(3, "tools/call", &json!({"name": "capabilities", "arguments": {}})),
        request(4, "tools/call", &json!({"name": "plan", "arguments": {"job": job}})),
        request(5, "tools/call", &json!({"name": "run", "arguments": {"job": job}})),
        request(6, "tools/call", &json!({"name": "run", "arguments": {"job": job}})),
        request(7, "tools/call", &json!({"name": "plan", "arguments": {"job": unreachable}})),
        request(8, "tools/call", &json!({"name": "explain", "arguments": {"code": "TARGET_UNREACHABLE"}})),
        request(9, "tools/call", &json!({"name": "codes", "arguments": {}})),
        request(10, "no/such", &json!({})),
        request(11, "ping", &json!({})),
    ]
    .join("\n")
        + "\n";

    let mut child = Command::new(&bin)
        .args(["serve", "--max-jobs", "1", "--max-seconds", "300"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(script.as_bytes())
        .expect("write");
    let output = child.wait_with_output().expect("wait");
    assert!(output.status.success(), "{:?}", output.status);
    let text = String::from_utf8(output.stdout).expect("utf-8");
    let responses: Vec<Value> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("each line is a JSON-RPC message"))
        .collect();
    assert_eq!(
        responses.len(),
        11,
        "one response per request, none for the notification"
    );
    let by_id = |id: u64| {
        responses
            .iter()
            .find(|r| r["id"] == id)
            .unwrap_or_else(|| panic!("response {id}"))
    };

    check_session(&by_id);
}

#[test]
fn calibration_scope_reaches_the_agent_without_a_coverage_claim() {
    let Some(bin) = binary() else { return };
    let job = json!({"mol": {"geom": H2}, "method": {"method": "MP2", "basis": "STO-3G"}});
    let script = [
        request(1, "initialize", &json!({"protocolVersion": "2024-11-05"})),
        request(
            2,
            "tools/call",
            &json!({"name": "plan", "arguments": {"job": job}}),
        ),
        request(
            3,
            "tools/call",
            &json!({"name": "run", "arguments": {"job": job}}),
        ),
        request(
            4,
            "tools/call",
            &json!({"name": "explain", "arguments": {"code": "CALIBRATION_UNVERIFIED"}}),
        ),
    ]
    .join("\n")
        + "\n";
    let responses = session(
        &bin,
        &["--max-jobs", "1", "--max-seconds", "300"],
        None,
        &script,
    );
    let by_id = |id| responses.iter().find(|r| r["id"] == id).expect("response");
    assert_eq!(
        structured(by_id(2))["calibration"][0]["status"],
        "unverified"
    );
    let run = structured(by_id(3));
    assert_eq!(run["status"], "ok");
    let method = run["unc"]["terms"]
        .as_array()
        .expect("terms")
        .iter()
        .find(|t| t["kind"] == "method")
        .expect("method");
    assert_eq!(method["basis"], "heuristic");
    assert!(method["coverage"].is_null());
    assert_eq!(method["calibration"]["nominal_coverage"], 0.9);
    assert_eq!(method["calibration"]["status"], "unverified");
    assert_eq!(by_id(4)["result"]["isError"], false);
    assert_eq!(structured(by_id(4))["remediated"], false);
    assert!(
        structured(by_id(4))["meaning"]
            .as_str()
            .expect("meaning")
            .contains("not certified")
    );
}

/// The assertions of the session, one tool at a time.
fn check_session<'a>(by_id: &dyn Fn(u64) -> &'a Value) {
    let init = by_id(1);
    assert_eq!(init["result"]["protocolVersion"], "2024-11-05");
    assert_eq!(init["result"]["serverInfo"]["name"], "qemicore");
    assert!(init["result"]["capabilities"]["tools"].is_object());

    let tools = by_id(2)["result"]["tools"]
        .as_array()
        .expect("tools")
        .clone();
    let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
    assert_eq!(
        names,
        [
            "capabilities",
            "codes",
            "manual",
            "session",
            "plan",
            "run",
            "graph",
            "query",
            "explain",
            "quantum"
        ]
    );
    assert!(tools.iter().all(|t| t["inputSchema"]["type"] == "object"));

    let capabilities = by_id(3);
    assert_eq!(capabilities["result"]["isError"], false);
    assert!(structured(capabilities)["engine"]["remediated_codes"].is_array());
    let as_text: Value = serde_json::from_str(
        capabilities["result"]["content"][0]["text"]
            .as_str()
            .expect("text"),
    )
    .expect("the text content is the same JSON");
    assert_eq!(&as_text, structured(capabilities));

    let plan = by_id(4);
    assert_eq!(plan["result"]["isError"], false);
    let run = by_id(5);
    assert_eq!(run["result"]["isError"], false);
    assert_eq!(structured(run)["status"], "ok");
    assert_eq!(
        structured(run)["run"]["id"],
        structured(plan)["run_id"],
        "the plan's id is the run's"
    );
    assert!(structured(run)["energy"]["total"].as_f64().expect("energy") < -1.0);

    let over = by_id(6);
    assert_eq!(over["result"]["isError"], true);
    assert_eq!(structured(over)["code"], "GUARDRAIL_JOBS", "{over}");
    assert!(
        structured(over)["error"]
            .as_str()
            .expect("message")
            .contains("ceiling"),
        "{over}"
    );

    let refused = by_id(7);
    assert_eq!(refused["result"]["isError"], true);
    assert_eq!(structured(refused)["status"], "fail");
    assert_eq!(structured(refused)["error"]["code"], "TARGET_UNREACHABLE");
    assert!(
        structured(refused)["remediation"]
            .as_array()
            .is_some_and(|r| !r.is_empty())
    );

    let explain = by_id(8);
    assert_eq!(structured(explain)["exit_code"], 11);
    assert_eq!(structured(explain)["remediated"], true);

    assert!(
        structured(by_id(9))["codes"]
            .as_array()
            .is_some_and(|c| c.len() >= 10)
    );
    assert_eq!(by_id(10)["error"]["code"], -32601);
    assert!(by_id(11)["result"].is_object());
}

/// The wall-time ceiling, both ways. CO₂/MP2/cc-pVQZ integral-direct is
/// priced by the plan at about 3.7 s, above one second, so it is refused
/// before it runs, with the estimate; CO₂/CCSD/cc-pVTZ has no timing model,
/// so it runs and comes back cancelled at the ceiling, as a whole document
/// marked by the guardrail.
#[test]
fn the_wall_time_ceiling_cancels_with_a_result() {
    let Some(bin) = binary() else { return };
    let priced = json!({
        "mol": {"geom": "C 0 0 0\nO 0 0 1.16\nO 0 0 -1.16\n"},
        "method": {"method": "MP2", "basis": "cc-pVQZ"},
        "engine": {"fock": "direct"}
    });
    let messages = session(
        &bin,
        &["--max-seconds", "1"],
        None,
        &(request(
            1,
            "tools/call",
            &json!({"name": "run", "arguments": {"job": priced}}),
        ) + "\n"),
    );
    let refused = structured(&messages[0]);
    assert_eq!(messages[0]["result"]["isError"], true);
    assert_eq!(refused["code"], "GUARDRAIL_WALL_TIME", "{refused}");
    assert_eq!(refused["outcome"], "refused");
    assert!(refused["requested"].as_f64().expect("the estimate") > 1.0);

    let job = json!({
        "mol": {"geom": "C 0 0 0\nO 0 0 1.16\nO 0 0 -1.16\n"},
        "method": {"method": "CCSD", "basis": "cc-pVTZ"}
    });
    let script = request(
        1,
        "tools/call",
        &json!({"name": "run", "arguments": {"job": job}}),
    ) + "\n";
    let mut child = Command::new(&bin)
        .args(["serve", "--max-seconds", "1"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(script.as_bytes())
        .expect("write");
    let output = child.wait_with_output().expect("wait");
    let text = String::from_utf8(output.stdout).expect("utf-8");
    let response: Value =
        serde_json::from_str(text.lines().next().expect("a response")).expect("json");
    assert_eq!(response["result"]["isError"], true);
    assert_eq!(
        structured(&response)["error"]["code"],
        "CANCELLED",
        "{response}"
    );
    assert_eq!(
        structured(&response)["guardrail"]["outcome"],
        "cancelled_by_guardrail"
    );
}

/// **`query` over MCP, against the session's own store.**
///
/// The agent surface's own gap: `query` was waiting on the store's
/// queryable half. It runs a job into the session's store and then asks the
/// question the store exists for, in the units a job spec writes.
///
/// The store is the operator's choice, not the caller's. A session started
/// without one refuses rather than reading a path the agent names, which would
/// be a filesystem read primitive wearing a chemistry tool's name.
#[test]
fn query_reads_the_sessions_store() {
    let Some(bin) = binary() else { return };
    let dir = std::env::temp_dir().join("qemicore-serve-test");
    std::fs::create_dir_all(&dir).expect("dir");
    let db = dir.join("served.qdb");
    let _ = std::fs::remove_file(&db);

    let job = json!({"mol": {"geom": H2}, "method": {"method": "HF", "basis": "STO-3G"}});
    let script = [
        request(
            1,
            "tools/call",
            &json!({"name": "run", "arguments": {"job": job}}),
        ),
        request(
            2,
            "tools/call",
            &json!({"name": "query", "arguments": {"max_error": "1 Ha"}}),
        ),
        request(
            3,
            "tools/call",
            &json!({"name": "query", "arguments": {"method": "CCSD(T)"}}),
        ),
        request(
            4,
            "tools/call",
            &json!({"name": "query", "arguments": {"no_such_filter": "x"}}),
        ),
    ]
    .join("\n")
        + "\n";

    let mut child = Command::new(&bin)
        .args(["serve", "--max-seconds", "300", "--store"])
        .arg(&db)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(script.as_bytes())
        .expect("write");
    let output = child.wait_with_output().expect("wait");
    assert!(output.status.success());
    let responses: Vec<Value> = String::from_utf8(output.stdout)
        .expect("utf-8")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("JSON-RPC"))
        .collect();
    assert_eq!(responses.len(), 4);

    let found = structured(&responses[1]);
    assert_eq!(found["count"], 1, "the run this session just did");
    assert_eq!(found["results"][0]["level"], "RHF/STO-3G");
    assert!(
        found["results"][0]["terms"]
            .as_array()
            .is_some_and(|t| !t.is_empty()),
        "a row carries the budget it was selected on"
    );
    assert_eq!(
        structured(&responses[2])["count"],
        0,
        "a filter that matches nothing answers nothing"
    );
    // A misspelled filter is a refusal. Accepting it would silently widen the
    // query, and the caller would read the wrong answer as the right one.
    assert!(responses[3].get("error").is_some(), "{:?}", responses[3]);
    let _ = std::fs::remove_file(&db);
}

/// Without a store, `query` says so instead of reading a path the caller names.
#[test]
fn query_without_a_store_refuses() {
    let Some(bin) = binary() else { return };
    let script = request(1, "tools/call", &json!({"name": "query", "arguments": {}})) + "\n";
    let mut child = Command::new(&bin)
        .args(["serve", "--max-seconds", "60"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(script.as_bytes())
        .expect("write");
    let output = child.wait_with_output().expect("wait");
    let response: Value = serde_json::from_str(
        String::from_utf8(output.stdout)
            .expect("utf-8")
            .lines()
            .next()
            .expect("a response"),
    )
    .expect("JSON-RPC");
    assert_eq!(response["result"]["isError"], true);
    assert!(
        structured(&response)["error"]
            .as_str()
            .is_some_and(|m| m.contains("--store")),
        "the refusal must name the flag that fixes it"
    );
}

/// **`explain` by run id reads the session's store**: the row `query` lists
/// and the whole document, for the run this session just did; an unknown id
/// is a refusal, and so is a session with no store.
#[test]
fn explain_by_run_id_reads_the_sessions_store() {
    let Some(bin) = binary() else { return };
    let dir = std::env::temp_dir().join("qemicore-serve-explain-test");
    std::fs::create_dir_all(&dir).expect("dir");
    let db = dir.join("explained.qdb");
    let _ = std::fs::remove_file(&db);

    let job = json!({"mol": {"geom": H2}, "method": {"method": "HF", "basis": "STO-3G"}});
    let first = [
        request(
            1,
            "tools/call",
            &json!({"name": "run", "arguments": {"job": job}}),
        ),
        request(2, "tools/call", &json!({"name": "query", "arguments": {}})),
    ]
    .join("\n")
        + "\n";
    let responses = session(
        &bin,
        &["--max-seconds", "300", "--store"],
        Some(&db),
        &first,
    );
    let run_id = structured(&responses[0])["run"]["id"]
        .as_str()
        .expect("run id")
        .to_owned();
    assert_eq!(structured(&responses[1])["results"][0]["run_id"], run_id);

    let second = [
        request(
            3,
            "tools/call",
            &json!({"name": "explain", "arguments": {"run_id": run_id}}),
        ),
        request(
            4,
            "tools/call",
            &json!({"name": "explain", "arguments": {"run_id": "deadbeef"}}),
        ),
        request(
            5,
            "tools/call",
            &json!({"name": "explain", "arguments": {}}),
        ),
    ]
    .join("\n")
        + "\n";
    let responses = session(
        &bin,
        &["--max-seconds", "300", "--store"],
        Some(&db),
        &second,
    );
    let explained = structured(&responses[0]);
    assert_eq!(explained["row"]["run_id"], run_id);
    assert_eq!(explained["result"]["run"]["id"], run_id);
    assert_eq!(explained["result"]["status"], "ok");
    assert!(
        explained["result"]["plan"].is_object(),
        "the plan travels with the document"
    );
    assert_eq!(
        responses[1]["result"]["isError"], true,
        "{:?}",
        responses[1]
    );
    assert!(
        responses[2].get("error").is_some(),
        "neither a code nor a run id: {:?}",
        responses[2]
    );

    let responses = session(
        &bin,
        &["--max-seconds", "300"],
        None,
        &(request(
            6,
            "tools/call",
            &json!({"name": "explain", "arguments": {"run_id": "x"}}),
        ) + "\n"),
    );
    assert_eq!(
        responses[0]["result"]["isError"], true,
        "no store: {:?}",
        responses[0]
    );
    let _ = std::fs::remove_file(&db);
}

/// One `serve` session over a script, its responses in order.
fn session(bin: &PathBuf, args: &[&str], store: Option<&PathBuf>, script: &str) -> Vec<Value> {
    let mut command = Command::new(bin);
    command.arg("serve").args(args);
    if let Some(store) = store {
        command.arg(store);
    }
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(script.as_bytes())
        .expect("write");
    let output = child.wait_with_output().expect("wait");
    assert!(output.status.success());
    String::from_utf8(output.stdout)
        .expect("utf-8")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("JSON-RPC"))
        .collect()
}

/// **Progress arrives as notifications when the client asks, and only then.**
///
/// A `run` carrying `_meta.progressToken` gets `notifications/progress` on
/// stdout while it runs — every one carrying the token, every one before the
/// response — and a `run` without the token gets none, since a client that
/// did not ask must not have its stream salted with messages it cannot
/// attribute.
#[test]
fn progress_is_notified_to_a_client_that_sent_a_token() {
    let Some(bin) = binary() else { return };
    let job = json!({"mol": {"geom": H2}, "method": {"method": "HF", "basis": "STO-3G"}});
    let script = [
        request(
            1,
            "tools/call",
            &json!({"name": "run", "arguments": {"job": job}, "_meta": {"progressToken": "t-1"}}),
        ),
        request(
            2,
            "tools/call",
            &json!({"name": "run", "arguments": {"job": job}}),
        ),
    ]
    .join("\n")
        + "\n";
    let messages = session(&bin, &["--max-seconds", "300"], None, &script);
    let progress: Vec<&Value> = messages
        .iter()
        .filter(|m| m["method"] == "notifications/progress")
        .collect();
    assert!(
        !progress.is_empty(),
        "no progress notifications: {messages:?}"
    );
    for p in &progress {
        assert_eq!(p["params"]["progressToken"], "t-1", "{p}");
        assert!(p["params"]["progress"].is_number(), "{p}");
        assert!(p["params"]["message"].is_string(), "{p}");
        assert!(p.get("id").is_none(), "a notification has no id: {p}");
    }
    let first_response = messages
        .iter()
        .position(|m| m["id"] == 1)
        .expect("the first run's response");
    let last_progress = messages
        .iter()
        .rposition(|m| m["method"] == "notifications/progress")
        .expect("progress");
    assert!(
        last_progress < first_response,
        "progress must precede its response"
    );
    assert_eq!(structured(&messages[first_response])["status"], "ok");
    let second_response = messages
        .iter()
        .position(|m| m["id"] == 2)
        .expect("the second run's response");
    assert!(
        messages[first_response + 1..second_response]
            .iter()
            .all(|m| m["method"] != "notifications/progress"),
        "the run without a token must not be notified"
    );
}

/// **A cancellation notification stops the run it names.**
///
/// The loop keeps reading while a job runs, so `notifications/cancelled`
/// reaches the job's token and the answer is the `CANCELLED` document — well
/// inside the wall-time ceiling, which is set far away so it cannot be what
/// cancelled. A `ping` sent during the run is answered before the run is.
#[test]
fn a_cancellation_notification_stops_the_run_it_names() {
    let Some(bin) = binary() else { return };
    let job = json!({
        "mol": {"geom": "C 0 0 0\nO 0 0 1.16\nO 0 0 -1.16\n"},
        "method": {"method": "MP2", "basis": "cc-pVTZ"},
        "engine": {"fock": "direct"}
    });
    let script = [
        request(7, "tools/call", &json!({"name": "run", "arguments": {"job": job}})),
        request(8, "ping", &json!({})),
        json!({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 7, "reason": "the agent changed its mind"}}).to_string(),
    ]
    .join("\n")
        + "\n";
    let started = std::time::Instant::now();
    let messages = session(&bin, &["--max-seconds", "600"], None, &script);
    let elapsed = started.elapsed();
    let ping = messages
        .iter()
        .position(|m| m["id"] == 8)
        .expect("ping answered");
    let run = messages
        .iter()
        .position(|m| m["id"] == 7)
        .expect("run answered");
    assert!(
        ping < run,
        "ping must be answered while the run is in flight"
    );
    assert_eq!(
        messages[run]["result"]["isError"], true,
        "{:?}",
        messages[run]
    );
    assert_eq!(
        structured(&messages[run])["error"]["code"],
        "CANCELLED",
        "{:?}",
        messages[run]
    );
    assert!(
        elapsed < std::time::Duration::from_mins(2),
        "a cancelled CO2/cc-pVTZ MP2 must not run to completion: {elapsed:?}"
    );
}

/// **A rate limit tells a looping agent when, not merely no.** With one
/// run a minute, the second `run` is refused with `retry_after_seconds` in
/// `(0, 60]`, and a `plan` between them — not a run — is answered.
#[test]
fn a_rate_limit_refuses_with_a_wait() {
    let Some(bin) = binary() else { return };
    let job = json!({"mol": {"geom": H2}, "method": {"method": "HF", "basis": "STO-3G"}});
    let script = [
        request(
            1,
            "tools/call",
            &json!({"name": "run", "arguments": {"job": job}}),
        ),
        request(
            2,
            "tools/call",
            &json!({"name": "plan", "arguments": {"job": job}}),
        ),
        request(
            3,
            "tools/call",
            &json!({"name": "run", "arguments": {"job": job}}),
        ),
    ]
    .join("\n")
        + "\n";
    let messages = session(
        &bin,
        &["--max-seconds", "300", "--max-jobs-per-minute", "1"],
        None,
        &script,
    );
    let first = messages.iter().find(|m| m["id"] == 1).expect("first run");
    assert_eq!(structured(first)["status"], "ok");
    let plan = messages.iter().find(|m| m["id"] == 2).expect("plan");
    assert!(
        plan["result"]["isError"] != true,
        "a plan is not a run: {plan}"
    );
    let second = messages.iter().find(|m| m["id"] == 3).expect("second run");
    assert_eq!(second["result"]["isError"], true, "{second}");
    let wait = structured(second)["retry_after_seconds"]
        .as_u64()
        .expect("a wait");
    assert!((1..=60).contains(&wait), "{wait}");
    assert!(
        structured(second)["error"]
            .as_str()
            .is_some_and(|e| e.contains("per minute")),
        "{second}"
    );
}

// ───────────────────────── the quantum tool and a planner ─────────────────────────

fn hardware(name: &str) -> String {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    std::fs::read_to_string(
        root.join("crates/qemicore-interop/tests/fixtures/hardware")
            .join(name),
    )
    .expect("fixture")
}

/// The Bell program's measured parity, as a quantum request.
fn bell_import() -> Value {
    json!({
        "schema": "qemicore.quantum-request/1",
        "task": {
            "verb": "import_results",
            "result": {"text": hardware("qiskit_basic_simulator.json")},
            "program": {"format": "qasm3", "text": hardware("bell.qasm")},
            "observables": [{"name": "Z0 Z1", "operator": {
                "format": "openfermion_qubit", "text": "1.0 [Z0 Z1]", "qubits": 2}}]
        }
    })
}

/// **A hardware result read back through the surface is cited like a run.**
/// The `quantum` tool answers the quantum document, records it in the
/// session's store, `query` with `quantum: true` lists it, and `explain`
/// finds it by the short id.
#[test]
fn the_quantum_tool_records_an_import_that_query_and_explain_resolve() {
    let Some(bin) = binary() else { return };
    let dir = std::env::temp_dir().join(format!("qemicore-serve-quantum-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    let db = dir.join("quantum.qdb");
    let _ = std::fs::remove_file(&db);
    let first = [
        request(
            1,
            "tools/call",
            &json!({"name": "quantum", "arguments": {"request": bell_import()}}),
        ),
        request(
            2,
            "tools/call",
            &json!({"name": "query", "arguments": {"quantum": true}}),
        ),
    ]
    .join("\n")
        + "\n";
    let responses = session(&bin, &["--store"], Some(&db), &first);
    let answer = structured(&responses[0]);
    assert_eq!(answer["status"], "ok", "{answer}");
    let value = answer["data"]["observables"][0]["value"]
        .as_f64()
        .expect("value");
    assert!((value - 1.0).abs() < 1e-15, "{value}");
    let hash = answer["content_hash"].as_str().expect("hash");
    let id = &hash[..8];
    let rows = &structured(&responses[1])["results"];
    assert_eq!(rows[0]["run_id"], id, "{rows}");
    assert_eq!(rows[0]["verb"], "import_results");
    // A later session reads it back from the store alone.
    let second = request(
        3,
        "tools/call",
        &json!({"name": "explain", "arguments": {"run_id": id}}),
    ) + "\n";
    let responses = session(&bin, &["--store"], Some(&db), &second);
    let explained = structured(&responses[0]);
    assert_eq!(
        explained["schema"], "qemicore.explain-quantum/1",
        "{explained}"
    );
    assert_eq!(explained["stored"]["data"]["observables"][0]["value"], 1.0);
    let _ = std::fs::remove_dir_all(&dir);
}

/// **An agent's proposed level goes through the never-worse check on `plan`
/// and `run` and comes back recorded.** A proposal the contract would not
/// accept is refused with the contract's level run in its place.
#[test]
fn a_planner_argument_is_judged_and_recorded() {
    let Some(bin) = binary() else { return };
    let job = json!({"mol": {"geom": H2}, "task": {"target": "20 kcal/mol"}});
    let card = json!({
        "schema": "qemicore.model-card.general/1",
        "model_id": "test.agent/1",
        "weights_hash": "0".repeat(64),
        "runtime": "a fixed proposal",
        "training_data": "none",
        "validity_domain": ["this test"],
        "out_of_distribution": "not measured",
        "fallback_conditions": ["never-worse refusal"],
        "deterministic_default": "qemicore.workflow.plan"
    });
    let planner = json!({
        "provider": {"id": "test.agent", "version": "1", "model_card": card},
        "proposal": {"method": "HF", "basis": "STO-3G"}
    });
    let script = [
        request(
            1,
            "tools/call",
            &json!({"name": "plan", "arguments": {"job": job, "planner": planner}}),
        ),
        request(
            2,
            "tools/call",
            &json!({"name": "run", "arguments": {"job": job, "planner": planner}}),
        ),
        request(
            3,
            "tools/call",
            &json!({"name": "plan", "arguments": {"job": job}}),
        ),
    ]
    .join("\n")
        + "\n";
    let responses = session(&bin, &["--max-seconds", "300"], None, &script);
    let plan = structured(&responses[0]);
    let decision = &plan["decisions"][0];
    assert_eq!(decision["site"], "workflow_plan", "{plan}");
    assert_eq!(decision["outcome"]["kind"], "refused", "{decision}");
    assert_eq!(decision["provider"]["id"], "test.agent");
    let ran = structured(&responses[1]);
    assert_eq!(ran["decisions"][0]["outcome"]["kind"], "refused", "{ran}");
    let default = structured(&responses[2]);
    assert_eq!(ran["plan"]["level"], default["plan"]["level"]);
    assert!(default.get("decisions").is_none());
}

// ───────────────────────────── over HTTP ─────────────────────────────

/// A served HTTP endpoint for the length of a test.
struct HttpServer {
    child: std::process::Child,
    address: String,
}

impl Drop for HttpServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

const TOKEN: &str = "test-token-0123456789abcdef";

fn http_server(bin: &PathBuf, extra: &[&str]) -> HttpServer {
    use std::io::BufRead;
    let mut child = Command::new(bin)
        .args(["serve", "--http", "127.0.0.1:0", "--max-seconds", "300"])
        .args(extra)
        .env("QEMICORE_SERVE_TOKEN", TOKEN)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn");
    let stderr = child.stderr.take().expect("stderr");
    let mut lines = std::io::BufReader::new(stderr).lines();
    let address = loop {
        let line = lines
            .next()
            .expect("the server reports its address")
            .expect("utf-8");
        if let Some(rest) = line.split("http://").nth(1) {
            break rest.trim_end_matches("/mcp").to_owned();
        }
    };
    // Keep reading stderr so the server never blocks on a full pipe.
    std::thread::spawn(move || for _ in lines {});
    HttpServer { child, address }
}

/// One HTTP request; the status, the session header and the body.
fn http(
    address: &str,
    method: &str,
    token: Option<&str>,
    session: Option<&str>,
    body: &Value,
) -> (u16, Option<String>, Value) {
    use std::fmt::Write as _;
    use std::io::Read;
    let mut stream = std::net::TcpStream::connect(address).expect("connect");
    let text = if body.is_null() {
        String::new()
    } else {
        body.to_string()
    };
    let mut head = format!(
        "{method} /mcp HTTP/1.1\r\nHost: {address}\r\nContent-Type: application/json\r\n\
         Accept: application/json, text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n",
        text.len()
    );
    if let Some(token) = token {
        let _ = write!(head, "Authorization: Bearer {token}\r\n");
    }
    if let Some(session) = session {
        let _ = write!(head, "Mcp-Session-Id: {session}\r\n");
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes()).expect("write");
    stream.write_all(text.as_bytes()).expect("write");
    let mut response = String::new();
    stream.read_to_string(&mut response).expect("read");
    let (head, body) = response.split_once("\r\n\r\n").expect("a response");
    let status = head
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .expect("status");
    let session = head.lines().find_map(|l| {
        l.split_once(':')
            .filter(|(n, _)| n.eq_ignore_ascii_case("mcp-session-id"))
            .map(|(_, v)| v.trim().to_owned())
    });
    let body = if body.trim().is_empty() {
        Value::Null
    } else {
        serde_json::from_str(body).expect("JSON body")
    };
    (status, session, body)
}

fn initialize(address: &str) -> String {
    let (status, session, body) = http(
        address,
        "POST",
        Some(TOKEN),
        None,
        &json!({"jsonrpc": "2.0", "id": 0, "method": "initialize",
                "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                           "clientInfo": {"name": "test", "version": "0"}}}),
    );
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["result"]["protocolVersion"], "2025-06-18");
    session.expect("a session id")
}

/// **Two clients at once over loopback HTTP, one store between them.** Each
/// opens its own session, runs a job, and gets its answer; a job is run one
/// at a time and neither request is lost. The tools are the stdio ones.
#[test]
fn two_http_clients_share_the_store_concurrently() {
    let Some(bin) = binary() else { return };
    let dir = std::env::temp_dir().join(format!("qemicore-serve-http-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    let db = dir.join("shared.qdb");
    let _ = std::fs::remove_file(&db);
    let server = http_server(&bin, &["--store", db.to_str().expect("utf-8")]);
    let address = server.address.clone();
    let geometries = [H2.to_owned(), "H 0 0 0\nH 0 0 0.80\n".to_owned()];
    let handles: Vec<_> = geometries
        .into_iter()
        .map(|geom| {
            let address = address.clone();
            std::thread::spawn(move || {
                let session = initialize(&address);
                let (status, _, listed) = http(
                    &address,
                    "POST",
                    Some(TOKEN),
                    Some(&session),
                    &json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}),
                );
                assert_eq!(status, 200);
                let names: Vec<&str> = listed["result"]["tools"]
                    .as_array()
                    .expect("tools")
                    .iter()
                    .filter_map(|t| t["name"].as_str())
                    .collect();
                assert!(
                    names.contains(&"run") && names.contains(&"quantum"),
                    "{names:?}"
                );
                let job =
                    json!({"mol": {"geom": geom}, "method": {"method": "HF", "basis": "STO-3G"}});
                let (status, _, answer) = http(
                    &address,
                    "POST",
                    Some(TOKEN),
                    Some(&session),
                    &json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                            "params": {"name": "run", "arguments": {"job": job}}}),
                );
                assert_eq!(status, 200, "{answer}");
                let result = &answer["result"]["structuredContent"];
                assert_eq!(result["status"], "ok", "{result}");
                result["run"]["id"].as_str().expect("id").to_owned()
            })
        })
        .collect();
    let ids: Vec<String> = handles
        .into_iter()
        .map(|h| h.join().expect("a client"))
        .collect();
    assert_ne!(ids[0], ids[1]);
    // Both runs are in the one store, visible to a third session.
    let session = initialize(&address);
    let (_, _, listed) = http(
        &address,
        "POST",
        Some(TOKEN),
        Some(&session),
        &json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": {"name": "query", "arguments": {}}}),
    );
    let rows = listed["result"]["structuredContent"]["results"]
        .as_array()
        .expect("rows")
        .clone();
    for id in &ids {
        assert!(
            rows.iter().any(|r| r["run_id"] == id.as_str()),
            "{id}: {rows:?}"
        );
    }
    // A notification is accepted with no body; an unknown session is 404.
    let (status, _, _) = http(
        &address,
        "POST",
        Some(TOKEN),
        Some(&session),
        &json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
    );
    assert_eq!(status, 202);
    let (status, _, _) = http(
        &address,
        "POST",
        Some(TOKEN),
        Some("no-such-session"),
        &json!({"jsonrpc": "2.0", "id": 4, "method": "ping"}),
    );
    assert_eq!(status, 404);
    drop(server);
    let _ = std::fs::remove_dir_all(&dir);
}

/// **No token, no answer.** A request without the bearer token, or with
/// another, is refused `401` before anything is read from it.
#[test]
fn an_http_request_without_the_token_is_refused() {
    let Some(bin) = binary() else { return };
    let server = http_server(&bin, &[]);
    let ping = json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}});
    for token in [None, Some("wrong-token-0123456789abcdef"), Some("")] {
        let (status, session, body) = http(&server.address, "POST", token, None, &ping);
        assert_eq!(status, 401, "{token:?}: {body}");
        assert!(session.is_none());
    }
    let (status, _, _) = http(&server.address, "GET", Some(TOKEN), None, &Value::Null);
    assert_eq!(status, 405, "no event stream");
}

/// **Loopback unless told otherwise.** A non-loopback bind is refused at
/// start, by name, and the process exits with the invalid-input code.
#[test]
fn a_non_loopback_bind_is_refused_by_default() {
    let Some(bin) = binary() else { return };
    let output = Command::new(&bin)
        .args(["serve", "--http", "0.0.0.0:0"])
        .env("QEMICORE_SERVE_TOKEN", TOKEN)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .expect("run");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("--allow-remote"), "{stderr}");
    let output = Command::new(&bin)
        .args(["serve", "--allow-remote"])
        .stdin(Stdio::null())
        .output()
        .expect("run");
    assert!(!output.status.success(), "--allow-remote alone is refused");
}
