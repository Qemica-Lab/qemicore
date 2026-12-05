//! The CI conformance loop: a policy with no model at
//! all completing a research loop — hypothesis → plan → run → escalate → stop —
//! through the served surface alone.
//!
//! The agent below is a small deterministic state machine. It speaks JSON-RPC
//! `tools/call` messages and reads the JSON documents that come back, exactly
//! as an MCP client does; it never calls the library. In process it talks to
//! `Surface::handle` (the tool surface `qemicore serve` renders onto stdio)
//! with an injected, frozen clock, so the only time a guardrail can read is
//! the plan's cost estimate — the same number on every machine — and the
//! loop's path does not depend on how fast the test machine is. One scenario
//! runs over the binary's stdio to show the transport is the same surface.
//!
//! # The hypothesis and the policy
//!
//! "HNC lies more than X kcal/mol above HCN." The policy plans both isomers
//! with `task.target` (letting the accuracy contract choose the level), stops
//! if the guardrails would not admit the runs, runs both, and reads the
//! `relative` section of the uncertainty report: the contract's error on a
//! relative energy at that level, which is what bounds a difference of two
//! energies at one level. It is applied once to the difference, not once per
//! species. Then:
//!
//! - if the relative section's applicability is `out_of_distribution`, the
//!   calibrated figure is not evidence and the policy stops without using it;
//! - if the interval about ΔE clears X, it stops with `supported` or
//!   `refuted`;
//! - otherwise it escalates by applying the dominant term's first `reduce`
//!   patch — the knob the report names — to both jobs, if the term is
//!   reducible, and stops `undecided` if it is not;
//! - any guardrail refusal stops it, with the code.
//!
//! It cites its evidence with `query` over the experiment and `explain` per
//! run id.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;

use qemicore::workflow::guardrails::{Limits, ManualClock};
use qemicore::workflow::surface::Surface;
use serde_json::{Value, json};

const KCAL: f64 = 627.509_474_063_1;
const HCN: &str = "H 0 0 -1.064\nC 0 0 0\nN 0 0 1.156";
const HNC: &str = "H 0 0 -0.994\nN 0 0 0\nC 0 0 1.169";
/// An "isomer" with its C-N distance far outside the benchmark molecules'.
const STRETCHED: &str = "H 0 0 -1.064\nC 0 0 0\nN 0 0 2.1";

/// How the agent reaches the server: one JSON-RPC request in, one response
/// out.
trait Transport {
    fn send(&mut self, request: &Value) -> Value;
}

/// The surface in process, as `qemicore serve` would answer.
struct InProcess(Surface);

impl Transport for InProcess {
    fn send(&mut self, request: &Value) -> Value {
        self.0.handle(request).expect("a request is answered")
    }
}

/// How the loop ended.
#[derive(Debug, Clone, PartialEq)]
enum Verdict {
    /// The interval about ΔE lies above X.
    Supported,
    /// The interval about ΔE lies below X.
    Refuted,
    /// The interval straddles X and nothing the report names reduces it.
    Undecided,
    /// A calibrated model the decision would rest on is out of distribution.
    OutOfDistribution,
    /// A guardrail refused: its code.
    Guardrail(String),
}

/// What the agent did, for the test to check.
#[derive(Debug)]
struct Trail {
    verdict: Verdict,
    /// Levels it ran, in order.
    levels: Vec<String>,
    /// ΔE and its interval at the last level run, kcal/mol.
    last: Option<(f64, f64, f64)>,
    /// Run ids it ran.
    runs: Vec<String>,
    /// Tool calls made.
    calls: usize,
    /// Whether the evidence was cited through `query` and `explain`.
    cited: bool,
}

struct Agent<'a, T: Transport> {
    transport: &'a mut T,
    next_id: u64,
    calls: usize,
}

impl<T: Transport> Agent<'_, T> {
    fn rpc(&mut self, method: &str, params: &Value) -> Value {
        self.next_id += 1;
        let response = self.transport.send(
            &json!({"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params}),
        );
        assert_eq!(response["id"], self.next_id, "{response}");
        response
    }

    /// A tool call: the structured document and whether it is an error.
    fn tool(&mut self, name: &str, arguments: &Value) -> (Value, bool) {
        self.calls += 1;
        let response = self.rpc("tools/call", &json!({"name": name, "arguments": arguments}));
        let result = &response["result"];
        (
            result["structuredContent"].clone(),
            result["isError"] == true,
        )
    }
}

/// The guardrail code in a refusal or on a result, when there is one.
fn guardrail(document: &Value) -> Option<String> {
    if document["schema"] == "guardrail/0.1" {
        return document["code"].as_str().map(str::to_owned);
    }
    document["guardrail"]["code"].as_str().map(str::to_owned)
}

/// RFC 6902 `add` / `replace` / `remove` on object members, as any client
/// would implement it — the agent links nothing of the engine's.
fn apply(job: &mut Value, patch: &Value) {
    for op in patch.as_array().expect("a JSON patch") {
        let path = op["path"].as_str().expect("a pointer");
        let mut keys: Vec<&str> = path.trim_start_matches('/').split('/').collect();
        let last = keys.pop().expect("a member");
        let mut node = &mut *job;
        for key in keys {
            node = node
                .as_object_mut()
                .expect("an object")
                .entry(key)
                .or_insert_with(|| json!({}));
        }
        let object = node.as_object_mut().expect("an object");
        match op["op"].as_str() {
            Some("add" | "replace") => {
                object.insert(last.to_owned(), op["value"].clone());
            }
            Some("remove") => {
                object.remove(last);
            }
            other => panic!("unexpected op {other:?}"),
        }
    }
}

/// The fixed policy. `threshold` is X in kcal/mol; `a` and `b` are the two
/// geometries, ΔE = E(b) − E(a).
// One state machine, read top to bottom: splitting it would hide the policy.
#[allow(clippy::too_many_lines)]
fn research<T: Transport>(
    transport: &mut T,
    a: &str,
    b: &str,
    threshold: f64,
    experiment: &str,
) -> Trail {
    let mut agent = Agent {
        transport,
        next_id: 0,
        calls: 0,
    };
    // Discover.
    let init = agent.rpc("initialize", &json!({"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "fixed-policy", "version": "0"}}));
    assert_eq!(init["result"]["serverInfo"]["name"], "qemicore");
    let tools = agent.rpc("tools/list", &json!({}));
    let names: Vec<&str> = tools["result"]["tools"]
        .as_array()
        .expect("tools")
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    for needed in ["capabilities", "plan", "run", "query", "explain"] {
        assert!(names.contains(&needed), "{needed}");
    }
    let (capabilities, _) = agent.tool("capabilities", &json!({}));
    assert!(capabilities["guardrails"]["in_force"].is_object());

    let intent = format!("hypothesis: E(B) - E(A) > {threshold} kcal/mol");
    let job = |geom: &str| {
        json!({"mol": {"geom": geom},
               "task": {"target": "80 kcal/mol", "experiment": experiment, "intent": intent}})
    };
    let mut jobs = [job(a), job(b)];
    let mut trail = Trail {
        verdict: Verdict::Undecided,
        levels: Vec::new(),
        last: None,
        runs: Vec::new(),
        calls: 0,
        cited: false,
    };
    let verdict = loop {
        // Plan both; stop on a refusal, or if the guardrails would not admit.
        let mut plans = Vec::new();
        let mut stop = None;
        for job in &jobs {
            let (plan, is_error) = agent.tool("plan", &json!({"job": job}));
            if let Some(code) = guardrail(&plan) {
                stop = Some(Verdict::Guardrail(code));
                break;
            }
            assert!(!is_error, "{plan}");
            if plan["guardrails"]["admitted"] != true {
                let code = plan["guardrails"]["refusals"][0]["code"]
                    .as_str()
                    .expect("a refusal")
                    .to_owned();
                stop = Some(Verdict::Guardrail(code));
                break;
            }
            // A decision resting on a model outside its distribution is not
            // made: the report says so before anything runs.
            if plan["uncertainty_report"]["applicability"]["relative"] == "out_of_distribution" {
                stop = Some(Verdict::OutOfDistribution);
                break;
            }
            plans.push(plan);
        }
        if let Some(verdict) = stop {
            break verdict;
        }
        // Run both.
        let mut results = Vec::new();
        for job in &jobs {
            let (result, is_error) = agent.tool("run", &json!({"job": job}));
            if let Some(code) = guardrail(&result) {
                stop = Some(Verdict::Guardrail(code));
                break;
            }
            assert!(!is_error, "{result}");
            trail
                .runs
                .push(result["run"]["id"].as_str().expect("id").to_owned());
            results.push(result);
        }
        if let Some(verdict) = stop {
            break verdict;
        }
        let level = results[0]["plan"]["level"]
            .as_str()
            .expect("level")
            .to_owned();
        assert_eq!(results[1]["plan"]["level"], level, "one level for both");
        trail.levels.push(level);
        let relative = &results[1]["uncertainty_report"]["relative"];
        if results[1]["uncertainty_report"]["applicability"]["relative"] == "out_of_distribution" {
            break Verdict::OutOfDistribution;
        }
        let energy = |r: &Value| r["energy"]["total"].as_f64().expect("energy");
        let delta = (energy(&results[1]) - energy(&results[0])) * KCAL;
        let minus = relative["minus"].as_f64().expect("interval") * KCAL;
        let plus = relative["plus"].as_f64().expect("interval") * KCAL;
        trail.last = Some((delta, delta - minus, delta + plus));
        if delta - minus > threshold {
            break Verdict::Supported;
        }
        if delta + plus < threshold {
            break Verdict::Refuted;
        }
        // Escalate the knob the dominant-term report names.
        let dominant = &relative["dominant"];
        if dominant["reducible"] != true {
            break Verdict::Undecided;
        }
        let patch = &dominant["reduce"][0]["action"]["patch"];
        for job in &mut jobs {
            apply(job, patch);
        }
    };
    // Cite the evidence: the experiment's rows and each run explained. The
    // citation is a tool call like any other, so a rate limit refuses it too;
    // the policy then reports its verdict uncited.
    let (rows, _) = agent.tool("query", &json!({"experiment": experiment}));
    if guardrail(&rows).is_none() && !trail.runs.is_empty() {
        let listed: Vec<&str> = rows["results"]
            .as_array()
            .expect("rows")
            .iter()
            .filter_map(|r| r["run_id"].as_str())
            .collect();
        for run in &trail.runs {
            assert!(listed.contains(&run.as_str()), "{run} not in {listed:?}");
        }
        let last = trail.runs.last().expect("a run").clone();
        let (explained, is_error) = agent.tool("explain", &json!({"run_id": last}));
        assert!(!is_error, "{explained}");
        assert_eq!(explained["asked"]["intent"], intent);
        assert!(
            explained["why"]["rationale"]
                .as_str()
                .expect("why")
                .starts_with("auto <- target")
        );
        trail.cited = true;
    }
    trail.verdict = verdict;
    trail.calls = agent.calls;
    trail
}

fn store(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("qemicore-conformance-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    let path = dir.join(name);
    let _ = std::fs::remove_file(&path);
    path
}

fn in_process(limits: Limits, name: &str) -> InProcess {
    InProcess(
        Surface::new(limits, Arc::new(ManualClock::new()), Some(store(name))).expect("surface"),
    )
}

/// **Escalate, then stop with a verdict.** At the loosest target the
/// contract runs RHF/6-31G; its interval about ΔE ≈ 8 kcal/mol reaches past
/// 45, so the policy tightens the target the dominant term names and climbs
/// to RHF/cc-pVDZ, whose interval lies below 45. (It climbed one rung
/// further, to MP2/cc-pVDZ, while HCN and HNC took the pooled closed-shell
/// reference term; as molecules of the first row their claim at every rung
/// is about 1 kcal/mol narrower.)
#[test]
fn the_policy_escalates_and_refutes() {
    let mut server = in_process(Limits::default(), "refute.qdb");
    let trail = research(&mut server, HCN, HNC, 45.0, "hnc-45");
    assert_eq!(trail.verdict, Verdict::Refuted, "{trail:?}");
    assert!(trail.cited);
    assert_eq!(trail.levels.first().map(String::as_str), Some("RHF/6-31G"));
    assert_eq!(trail.levels.last().map(String::as_str), Some("RHF/cc-pVDZ"));
    assert!(trail.levels.len() >= 2, "it escalated: {trail:?}");
    let (delta, _, upper) = trail.last.expect("an interval");
    assert!(delta > 0.0 && upper < 45.0, "{trail:?}");
}

/// **A job ceiling stops it.** Two jobs are one rung; the escalation's plan
/// reports that the session would not admit another run, and the policy
/// stops on the plan rather than being refused mid-pair.
#[test]
fn the_policy_stops_at_the_job_ceiling() {
    let limits = Limits {
        session_jobs: Some(2),
        ..Limits::default()
    };
    let mut server = in_process(limits, "jobs.qdb");
    let trail = research(&mut server, HCN, HNC, 45.0, "hnc-jobs");
    assert_eq!(trail.verdict, Verdict::Guardrail("GUARDRAIL_JOBS".into()));
    assert_eq!(trail.levels, ["RHF/6-31G"]);
}

/// **A wall-time ceiling stops it, on the estimate.** The plan prices the
/// RHF/6-31G pair at about 1.1 ms and the RHF/cc-pVDZ pair at about 7.8 ms,
/// so under a 3 ms ceiling the escalation is refused before it computes
/// anything; the clock is frozen, so nothing but the estimate could have
/// refused it.
#[test]
fn the_policy_stops_at_the_wall_time_ceiling() {
    let limits = Limits {
        call_seconds: 0.003,
        ..Limits::default()
    };
    let mut server = in_process(limits, "time.qdb");
    let trail = research(&mut server, HCN, HNC, 45.0, "hnc-time");
    assert_eq!(
        trail.verdict,
        Verdict::Guardrail("GUARDRAIL_WALL_TIME".into())
    );
    assert_eq!(trail.levels, ["RHF/6-31G"]);
}

/// **A rate limit stops it.** Six tool calls a minute: capabilities, two
/// plans, two runs and the escalation's first plan; its second is refused.
#[test]
fn the_policy_stops_at_the_rate_limit() {
    let limits = Limits {
        requests_per_minute: Some(6),
        ..Limits::default()
    };
    let mut server = in_process(limits, "rate.qdb");
    let trail = research(&mut server, HCN, HNC, 45.0, "hnc-rate");
    assert_eq!(trail.verdict, Verdict::Guardrail("GUARDRAIL_RATE".into()));
    assert_eq!(trail.levels, ["RHF/6-31G"]);
    assert!(!trail.cited, "the citation is rate limited too");
    assert_eq!(
        trail.calls, 8,
        "six admitted, the refused plan, the refused query"
    );
}

/// **It does not use a model out of its distribution.** One "isomer" has a
/// C-N distance far outside the benchmark molecules', so the reference rung's
/// held-out model the contract's interval rests on is out of domain for it;
/// the plan says so and the policy stops before running anything.
#[test]
fn the_policy_refuses_to_decide_on_an_out_of_distribution_model() {
    let mut server = in_process(Limits::default(), "ood.qdb");
    let trail = research(&mut server, HCN, STRETCHED, 45.0, "hnc-ood");
    assert_eq!(trail.verdict, Verdict::OutOfDistribution);
    assert!(trail.runs.is_empty(), "nothing ran: {trail:?}");
}

/// The binary's stdio, one request and one response per line.
struct Stdio_ {
    child: std::process::Child,
    lines: std::io::Lines<std::io::BufReader<std::process::ChildStdout>>,
}

impl Transport for Stdio_ {
    fn send(&mut self, request: &Value) -> Value {
        let stdin = self.child.stdin.as_mut().expect("stdin");
        writeln!(stdin, "{request}").expect("write");
        stdin.flush().expect("flush");
        loop {
            let line = self.lines.next().expect("a line").expect("utf-8");
            let message: Value = serde_json::from_str(&line).expect("JSON-RPC");
            // Progress notifications are not answers.
            if message.get("id").is_some() {
                return message;
            }
        }
    }
}

/// **The same loop over the binary's stdio.** The transport is a rendering:
/// the policy reaches the same verdict through `qemicore serve`.
#[test]
fn the_same_policy_over_stdio() {
    use std::io::BufRead;
    let mut dir = std::env::current_exe().expect("exe");
    dir.pop();
    dir.pop();
    let bin = dir.join(format!("qemicore{}", std::env::consts::EXE_SUFFIX));
    if !bin.is_file() {
        return;
    }
    let db = store("stdio.qdb");
    let mut child = Command::new(&bin)
        .arg("serve")
        .arg("--store")
        .arg(&db)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn");
    let stdout = child.stdout.take().expect("stdout");
    let mut transport = Stdio_ {
        child,
        lines: std::io::BufReader::new(stdout).lines(),
    };
    let trail = research(&mut transport, HCN, HNC, 45.0, "hnc-stdio");
    drop(transport.child.stdin.take());
    let _ = transport.child.wait();
    assert_eq!(trail.verdict, Verdict::Refuted, "{trail:?}");
    assert_eq!(trail.levels.last().map(String::as_str), Some("RHF/cc-pVDZ"));
}
