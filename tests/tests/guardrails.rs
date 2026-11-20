//! Guardrails enforced by the engine, through the
//! library entry points the served interface calls.
//!
//! Every test drives `qemicore_workflow::surface::Surface` — the same tool
//! surface `qemicore serve` exposes — with an injected clock, so rates and
//! ceilings are exercised exactly and nothing sleeps. A frozen clock leaves
//! only the plan's cost estimate able to refuse on time; a stepping clock
//! makes the cancellation path deterministic.

use std::sync::Arc;
use std::time::Duration;

use qemicore::workflow::guardrails::{Limits, ManualClock};
use qemicore::workflow::surface::Surface;
use serde_json::{Value, json};

const H2: &str = "H 0 0 0\nH 0 0 0.74";
const WATER: &str = "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692";

fn surface(limits: Limits, clock: Arc<ManualClock>, store: Option<std::path::PathBuf>) -> Surface {
    Surface::new(limits, clock, store).expect("valid limits")
}

/// One `tools/call` through the surface's JSON-RPC handler: the structured
/// document and whether it is an error.
fn call(surface: &Surface, name: &str, arguments: &Value) -> (Value, bool) {
    let response = surface
        .handle(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                        "params": {"name": name, "arguments": arguments}}))
        .expect("a request is answered");
    let result = &response["result"];
    assert!(result.is_object(), "{response}");
    (
        result["structuredContent"].clone(),
        result["isError"].as_bool().expect("isError"),
    )
}

fn h2() -> Value {
    json!({"mol": {"geom": H2}, "method": {"method": "RHF", "basis": "STO-3G"}})
}

#[test]
fn the_request_rate_is_a_token_bucket_on_the_injected_clock() {
    let clock = Arc::new(ManualClock::new());
    let s = surface(
        Limits {
            requests_per_minute: Some(2),
            ..Limits::default()
        },
        clock.clone(),
        None,
    );
    assert!(!call(&s, "codes", &json!({})).1);
    assert!(!call(&s, "codes", &json!({})).1);
    let (refused, is_error) = call(&s, "codes", &json!({}));
    assert!(is_error);
    assert_eq!(refused["code"], "GUARDRAIL_RATE");
    assert_eq!(refused["limit"], "rate");
    assert_eq!(refused["scope"], "interface");
    assert_eq!(refused["outcome"], "refused");
    assert_eq!(refused["retry_after_seconds"], 30, "60 s / 2 per minute");
    assert_eq!(refused["remediation"][0]["trigger"], "GUARDRAIL_RATE");
    clock.advance(Duration::from_secs(29));
    assert!(call(&s, "codes", &json!({})).1, "one second short");
    clock.advance(Duration::from_secs(1));
    assert!(
        !call(&s, "codes", &json!({})).1,
        "refilled at the stated wait"
    );
    clock.advance(Duration::from_secs(30));
    let (session, _) = call(&s, "session", &json!({}));
    assert_eq!(session["schema"], "session/0.1");
    assert_eq!(session["usage"]["refused"]["GUARDRAIL_RATE"], 2);
}

#[test]
fn the_session_job_ceiling_and_job_rate_refuse_with_typed_reports() {
    let s = surface(
        Limits {
            session_jobs: Some(1),
            ..Limits::default()
        },
        Arc::new(ManualClock::new()),
        None,
    );
    let (first, is_error) = call(&s, "run", &json!({"job": h2()}));
    assert!(!is_error, "{first}");
    assert_eq!(first["status"], "ok");
    let (plan, _) = call(&s, "plan", &json!({"job": h2()}));
    assert_eq!(
        plan["guardrails"]["admitted"], false,
        "the plan says so first"
    );
    assert_eq!(plan["guardrails"]["refusals"][0]["code"], "GUARDRAIL_JOBS");
    let (second, is_error) = call(&s, "run", &json!({"job": h2()}));
    assert!(is_error);
    assert_eq!(second["code"], "GUARDRAIL_JOBS");
    assert_eq!(second["ceiling"], 1.0);
    assert_eq!(second["used"], 1.0);

    let rate = surface(
        Limits {
            jobs_per_minute: Some(1),
            ..Limits::default()
        },
        Arc::new(ManualClock::new()),
        None,
    );
    assert!(!call(&rate, "run", &json!({"job": h2()})).1);
    let (refused, _) = call(&rate, "run", &json!({"job": h2()}));
    assert_eq!(refused["code"], "GUARDRAIL_RATE");
    assert_eq!(refused["scope"], "session");
    assert_eq!(refused["retry_after_seconds"], 60);
}

/// The plan prices water/MP2/cc-pVDZ (a heuristic) above a 1 ms ceiling, so
/// the run is refused before anything is computed — on the call's ceiling,
/// and on the session's when that is the tighter.
#[test]
fn a_priced_job_above_the_wall_time_ceiling_is_refused_before_it_runs() {
    let job = json!({"mol": {"geom": WATER}, "method": {"method": "MP2", "basis": "cc-pVDZ"}});
    for (limits, scope) in [
        (
            Limits {
                call_seconds: 0.001,
                ..Limits::default()
            },
            "call",
        ),
        (
            Limits {
                session_seconds: Some(0.001),
                ..Limits::default()
            },
            "session",
        ),
    ] {
        let s = surface(limits, Arc::new(ManualClock::new()), None);
        let (plan, _) = call(&s, "plan", &json!({"job": job}));
        let estimate = plan["cost"]["seconds"].as_f64().expect("a priced plan");
        assert_eq!(plan["guardrails"]["time_enforcement"], "estimate");
        let (refused, is_error) = call(&s, "run", &json!({"job": job}));
        assert!(is_error);
        assert_eq!(refused["code"], "GUARDRAIL_WALL_TIME", "{refused}");
        assert_eq!(refused["scope"], scope);
        assert_eq!(refused["requested"].as_f64(), Some(estimate));
        assert_eq!(refused["estimate"]["source"], "plan.cost");
        assert_eq!(refused["estimate"]["confidence"], "heuristic");
        assert_eq!(
            plan["guardrails"]["refusals"][0], refused,
            "plan and run agree"
        );
        let (session, _) = call(&s, "session", &json!({}));
        assert_eq!(session["usage"]["jobs"], 0, "a refused run is not a job");
    }
}

/// A run admitted under the ceiling is cancelled at it through its context:
/// the answer is a complete CANCELLED document, marked by the guardrail. The
/// stepping clock passes the deadline on its first reading after the start,
/// so the cancellation is deterministic.
#[test]
fn a_run_past_the_ceiling_is_cancelled_with_a_complete_document() {
    let clock = Arc::new(ManualClock::stepping(Duration::from_hours(1)));
    let s = surface(
        Limits {
            call_seconds: 600.0,
            ..Limits::default()
        },
        clock,
        None,
    );
    let job = json!({"mol": {"geom": WATER}, "method": {"method": "MP2", "basis": "cc-pVDZ"}});
    let (result, is_error) = call(&s, "run", &json!({"job": job}));
    assert!(is_error);
    assert_eq!(result["status"], "fail");
    assert_eq!(result["error"]["code"], "CANCELLED");
    assert_eq!(result["guardrail"]["code"], "GUARDRAIL_WALL_TIME");
    assert_eq!(result["guardrail"]["outcome"], "cancelled_by_guardrail");
    assert!(
        result["remediation"]
            .as_array()
            .expect("remediation")
            .iter()
            .any(|r| r["trigger"] == "GUARDRAIL_WALL_TIME"),
        "{result}"
    );
    // Never half-written: the document is a whole result.
    let mut stored = result.clone();
    let object = stored.as_object_mut().expect("object");
    object.remove("guardrail");
    object.remove("uncertainty_report");
    qemicore::common::schema::result::CalcResult::from_json(&stored.to_string())
        .expect("a complete result document");
    let (session, _) = call(&s, "session", &json!({}));
    assert_eq!(session["usage"]["cancelled"], 1);
}

#[test]
fn memory_is_refused_above_the_session_ceiling_and_when_the_plan_does_not_fit() {
    let s = surface(
        Limits {
            call_memory_bytes: 1 << 30,
            session_memory_bytes: 1 << 30,
            ..Limits::default()
        },
        Arc::new(ManualClock::new()),
        None,
    );
    let (refused, is_error) = call(&s, "plan", &json!({"job": h2(), "memory_gib": 2}));
    assert!(is_error);
    assert_eq!(refused["code"], "GUARDRAIL_MEMORY");
    assert_eq!(refused["scope"], "session");

    // Benzene MP2 in cc-pVDZ, dense: 114 functions, and the exact correlation
    // keeps the 1.35 GB four-index array. (A Hartree-Fock single point holds
    // only the 172 MB packed array, which fits.)
    let benzene = "C 0 1.396 0\nC 1.209 0.698 0\nC 1.209 -0.698 0\nC 0 -1.396 0\nC -1.209 -0.698 0\nC -1.209 0.698 0\nH 0 2.479 0\nH 2.147 1.240 0\nH 2.147 -1.240 0\nH 0 -2.479 0\nH -2.147 -1.240 0\nH -2.147 1.240 0";
    let job = json!({"mol": {"geom": benzene}, "method": {"method": "MP2", "basis": "cc-pVDZ"},
                     "engine": {"fock": "dense"}});
    let (refused, is_error) = call(&s, "run", &json!({"job": job}));
    assert!(is_error);
    assert_eq!(refused["code"], "GUARDRAIL_MEMORY", "{refused}");
    assert_eq!(refused["scope"], "call");
    assert!(refused["requested"].as_f64().expect("the plan's need") > (1u64 << 30) as f64);
    // The engine's own ways through, re-keyed: each patch is admitted.
    let patches: Vec<&Value> = refused["remediation"]
        .as_array()
        .expect("remediation")
        .iter()
        .filter(|r| r["action"]["kind"] == "patch")
        .collect();
    assert!(!patches.is_empty(), "{refused}");
    for way in patches {
        assert_eq!(way["trigger"], "GUARDRAIL_MEMORY");
        let ops: Vec<qemicore::common::schema::remediation::PatchOp> =
            serde_json::from_value(way["action"]["patch"].clone()).expect("ops");
        let mut patched = job.clone();
        qemicore::common::schema::remediation::apply(&mut patched, &ops).expect("applies");
        let (plan, _) = call(&s, "plan", &json!({"job": patched}));
        assert_eq!(plan["guardrails"]["admitted"], true, "{way} -> {plan}");
    }
}

#[test]
fn the_store_growth_ceilings_keep_results_out_and_then_refuse() {
    let dir = std::env::temp_dir().join(format!("qemicore-guardrails-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    let db = dir.join("disk.qdb");
    let _ = std::fs::remove_file(&db);

    let s = surface(
        Limits {
            call_disk_bytes: 1024,
            ..Limits::default()
        },
        Arc::new(ManualClock::new()),
        Some(db.clone()),
    );
    let (result, is_error) = call(&s, "run", &json!({"job": h2()}));
    assert!(!is_error, "the result itself is returned");
    assert_eq!(result["guardrail"]["code"], "GUARDRAIL_DISK");
    assert_eq!(result["guardrail"]["outcome"], "not_recorded");
    assert_eq!(result["guardrail"]["scope"], "call");
    let (rows, _) = call(&s, "query", &json!({}));
    assert_eq!(rows["count"], 0, "and was not recorded");

    let _ = std::fs::remove_file(&db);
    let s = surface(
        Limits {
            session_disk_bytes: Some(1024),
            ..Limits::default()
        },
        Arc::new(ManualClock::new()),
        Some(db.clone()),
    );
    let (result, _) = call(&s, "run", &json!({"job": h2()}));
    assert_eq!(result["guardrail"]["outcome"], "not_recorded");
    assert_eq!(result["guardrail"]["scope"], "session");
    let (refused, is_error) = call(&s, "run", &json!({"job": h2()}));
    assert!(is_error);
    assert_eq!(refused["code"], "GUARDRAIL_DISK");
    assert_eq!(refused["outcome"], "refused");
    let _ = std::fs::remove_file(&db);
    let _ = std::fs::remove_dir(&dir);
}

#[test]
fn the_defaults_are_finite_and_visible_in_capabilities() {
    let s = surface(Limits::default(), Arc::new(ManualClock::new()), None);
    let (capabilities, _) = call(&s, "capabilities", &json!({}));
    let guardrails = &capabilities["guardrails"];
    assert_eq!(guardrails["schema"], "guardrail/0.1");
    let limits = guardrails["limits"].as_array().expect("limits");
    assert_eq!(limits.len(), 10);
    for limit in limits {
        assert!(!limit["default"].is_null(), "{limit} defaults to unlimited");
    }
    assert_eq!(guardrails["in_force"]["session_jobs"], 1000);
    let codes: Vec<&str> = guardrails["codes"]
        .as_array()
        .expect("codes")
        .iter()
        .filter_map(|c| c["code"].as_str())
        .collect();
    for code in codes {
        let (explained, is_error) = call(&s, "explain", &json!({"code": code}));
        assert!(!is_error);
        assert_eq!(explained["kind"], "guardrail");
    }
}

#[test]
fn concurrency_counts_calls_admitted_and_not_answered() {
    let s = surface(
        Limits {
            concurrent_calls: 1,
            ..Limits::default()
        },
        Arc::new(ManualClock::new()),
        None,
    );
    let held = s.admit().expect("one slot");
    let (refused, is_error) = call(&s, "codes", &json!({}));
    assert!(is_error);
    assert_eq!(refused["code"], "GUARDRAIL_CONCURRENCY");
    drop(held);
    assert!(!call(&s, "codes", &json!({})).1);
}

/// Optimise H2, then frequencies and a single point at the optimised
/// structure: three steps, each a job.
fn chain() -> Value {
    json!({
        "defaults": {"method": {"method": "RHF", "basis": "STO-3G"}},
        "step": [
            {"name": "opt", "mol": {"geom": "H 0 0 0\nH 0 0 0.80\n"}, "task": {"prop": "optimize"}},
            {"name": "freq", "geometry_from": "opt", "task": {"prop": "frequencies"}},
            {"name": "sp", "geometry_from": "opt", "task": {"prop": "energy"},
             "method": {"method": "RHF", "basis": "6-31G"}}
        ]
    })
}

/// A graph document with the wall times, which vary between runs, removed.
fn steady(document: &Value) -> Value {
    let mut copy = document.clone();
    copy.as_object_mut().expect("object").remove("wall_seconds");
    for step in copy["steps"].as_array_mut().expect("steps") {
        step.as_object_mut().expect("step").remove("wall_seconds");
    }
    copy
}

fn graph_spec() -> qemicore::common::schema::graph::GraphSpec {
    qemicore::common::schema::graph::GraphSpec::from_json(&chain().to_string()).expect("graph")
}

/// **The served graph is the library's graph, counted as its steps.** The
/// `graph` tool answers with `graph::execute`'s document; every step is a
/// job against the session's ceiling; `plan: true` is `graph::plan`; a
/// recorded graph runs again from the session's store by its id, all cache
/// hits; arguments that name both or neither source are protocol errors.
#[test]
fn the_graph_tool_is_the_library_graph_under_the_session() {
    let dir =
        std::env::temp_dir().join(format!("qemicore-guardrails-graph-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    let db = dir.join("graph.qdb");
    let _ = std::fs::remove_file(&db);
    let s = surface(
        Limits::default(),
        Arc::new(ManualClock::new()),
        Some(db.clone()),
    );

    let (served, is_error) = call(&s, "graph", &json!({"graph": chain()}));
    assert!(!is_error, "{served}");
    assert!(served.get("guardrail").is_none());
    let direct =
        qemicore::workflow::graph::execute(&qemicore::common::ctx::Ctx::new(), &graph_spec(), None)
            .expect("runs");
    let direct = serde_json::to_value(&direct).expect("json");
    assert_eq!(steady(&served), steady(&direct));
    let (session, _) = call(&s, "session", &json!({}));
    assert_eq!(
        session["usage"]["jobs"], 3,
        "a graph is as many jobs as steps"
    );

    let id = served["graph_id"].as_str().expect("id");
    let (replayed, is_error) = call(&s, "graph", &json!({"id": id}));
    assert!(!is_error, "{replayed}");
    assert_eq!(replayed["cache_hits"], 3);
    assert_eq!(replayed["graph_hash"], served["graph_hash"]);
    for (a, b) in served["steps"]
        .as_array()
        .expect("steps")
        .iter()
        .zip(replayed["steps"].as_array().expect("steps"))
    {
        assert_eq!(a["run_id"], b["run_id"]);
        assert_eq!(a["energy"], b["energy"]);
    }
    let (missing, is_error) = call(&s, "graph", &json!({"id": "00000000"}));
    assert!(is_error);
    assert_eq!(missing["error"]["code"], "INVALID_INPUT");

    let (plan, is_error) = call(&s, "graph", &json!({"graph": chain(), "plan": true}));
    assert!(!is_error);
    let direct = qemicore::workflow::graph::plan(
        &qemicore::common::ctx::Ctx::new().with_memory_limit(Limits::default().call_memory_bytes),
        &graph_spec(),
    )
    .expect("plans");
    assert_eq!(plan, serde_json::to_value(&direct).expect("json"));

    let (bad, is_error) = call(
        &s,
        "graph",
        &json!({"graph": {"step": [{"name": "a", "geometry_from": "b", "task": {"prop": "optimize"}},
                                   {"name": "b", "geometry_from": "a", "task": {"prop": "optimize"}}]}}),
    );
    assert!(is_error);
    assert_eq!(bad["error"]["code"], "INVALID_INPUT");
    for arguments in [
        json!({}),
        json!({"graph": chain(), "id": id}),
        json!({"id": 7}),
    ] {
        let response = s
            .handle(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                            "params": {"name": "graph", "arguments": arguments}}))
            .expect("answered");
        assert_eq!(response["error"]["code"], -32602, "{arguments}");
    }
    let bare = surface(Limits::default(), Arc::new(ManualClock::new()), None);
    let (no_store, is_error) = call(&bare, "graph", &json!({"id": id}));
    assert!(is_error);
    assert!(
        no_store["error"]
            .as_str()
            .expect("text")
            .contains("--store")
    );
    let _ = std::fs::remove_file(&db);
    let _ = std::fs::remove_dir(&dir);
}

/// **A graph meets every ceiling a run does.** Its steps would pass the job
/// ceiling: refused whole, nothing counted. Its plan's summed estimate is
/// above the wall-time ceiling: refused with the estimate. Past the ceiling
/// on the clock: cancelled through its context, the document complete and
/// every step not reached blocked by `[cancelled]`. A memory request above
/// the session's ceiling, and a largest step that does not fit the call's:
/// refused. A store allowance too small: the graph is returned and not
/// recorded.
#[test]
#[allow(clippy::too_many_lines)] // one scenario read top to bottom
fn a_graph_meets_every_ceiling_a_run_does() {
    let s = surface(
        Limits {
            session_jobs: Some(2),
            ..Limits::default()
        },
        Arc::new(ManualClock::new()),
        None,
    );
    let (refused, is_error) = call(&s, "graph", &json!({"graph": chain()}));
    assert!(is_error);
    assert_eq!(refused["code"], "GUARDRAIL_JOBS", "{refused}");
    assert_eq!(refused["requested"], 3.0);
    let (session, _) = call(&s, "session", &json!({}));
    assert_eq!(session["usage"]["jobs"], 0);

    let s = surface(
        Limits {
            // The chain is priced at 9.5e-7 s: two STO-3G H2 steps at
            // 5.3e-8 s and a 6-31G one at 8.4e-7 s.
            call_seconds: 1e-7,
            ..Limits::default()
        },
        Arc::new(ManualClock::new()),
        None,
    );
    let (plan, _) = call(&s, "graph", &json!({"graph": chain(), "plan": true}));
    let estimate = plan["predicted_seconds"].as_f64().expect("a sum");
    assert!(estimate > 1e-7, "{plan}");
    let (refused, is_error) = call(&s, "graph", &json!({"graph": chain()}));
    assert!(is_error);
    assert_eq!(refused["code"], "GUARDRAIL_WALL_TIME", "{refused}");
    assert_eq!(refused["requested"].as_f64(), Some(estimate));
    assert_eq!(
        refused["estimate"]["source"],
        "graph_plan.predicted_seconds"
    );

    let s = surface(
        Limits {
            call_seconds: 600.0,
            ..Limits::default()
        },
        Arc::new(ManualClock::stepping(Duration::from_hours(1))),
        None,
    );
    let (stopped, is_error) = call(&s, "graph", &json!({"graph": chain()}));
    assert!(is_error);
    assert_eq!(stopped["status"], "fail");
    assert_eq!(stopped["guardrail"]["code"], "GUARDRAIL_WALL_TIME");
    assert_eq!(stopped["guardrail"]["outcome"], "cancelled_by_guardrail");
    let mut document = stopped.clone();
    document
        .as_object_mut()
        .expect("object")
        .remove("guardrail");
    let document = qemicore::common::schema::graph::GraphResult::from_json(&document.to_string())
        .expect("a complete graph document");
    assert_eq!(document.steps.len(), 3);
    for step in &document.steps {
        assert_eq!(step.blocked_by, ["[cancelled]"], "{}", step.name);
    }
    let (session, _) = call(&s, "session", &json!({}));
    assert_eq!(session["usage"]["cancelled"], 1);

    let s = surface(
        Limits {
            call_memory_bytes: 1 << 30,
            session_memory_bytes: 1 << 30,
            ..Limits::default()
        },
        Arc::new(ManualClock::new()),
        None,
    );
    let (refused, _) = call(&s, "graph", &json!({"graph": chain(), "memory_gib": 2}));
    assert_eq!(refused["code"], "GUARDRAIL_MEMORY");
    assert_eq!(refused["scope"], "session");
    let benzene = "C 0 1.396 0\nC 1.209 0.698 0\nC 1.209 -0.698 0\nC 0 -1.396 0\nC -1.209 -0.698 0\nC -1.209 0.698 0\nH 0 2.479 0\nH 2.147 1.240 0\nH 2.147 -1.240 0\nH 0 -2.479 0\nH -2.147 -1.240 0\nH -2.147 1.240 0";
    // MP2 keeps the full array; see the run case above.
    let large = json!({"step": [{"name": "big", "mol": {"geom": benzene}, "task": {"prop": "energy"},
                                 "method": {"method": "MP2", "basis": "cc-pVDZ"},
                                 "engine": {"fock": "dense"}}]});
    let (refused, is_error) = call(&s, "graph", &json!({"graph": large}));
    assert!(is_error);
    assert_eq!(refused["code"], "GUARDRAIL_MEMORY", "{refused}");
    assert_eq!(refused["scope"], "call");
    assert!(refused["error"].as_str().expect("text").contains("\"big\""));

    let dir =
        std::env::temp_dir().join(format!("qemicore-guardrails-gdisk-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    let db = dir.join("disk.qdb");
    let _ = std::fs::remove_file(&db);
    let s = surface(
        Limits {
            call_disk_bytes: 1024,
            ..Limits::default()
        },
        Arc::new(ManualClock::new()),
        Some(db.clone()),
    );
    let (kept, is_error) = call(&s, "graph", &json!({"graph": chain()}));
    assert!(!is_error, "the graph itself is returned");
    assert_eq!(kept["guardrail"]["code"], "GUARDRAIL_DISK");
    assert_eq!(kept["guardrail"]["outcome"], "not_recorded");
    assert!(
        qemicore::workflow::graph::store::list(&db)
            .expect("lists")
            .is_empty(),
        "and the graph was not recorded"
    );
    let _ = std::fs::remove_file(&db);
    let _ = std::fs::remove_dir(&dir);
}

/// **A network that climbs is counted with the jobs its climb can add.**
/// `H2 + Li2 → 2 LiH` generated at RHF/STO-3G is seven steps; climbing, it
/// can add a single point per species and the answer step again, four more.
/// Under a ceiling of ten jobs the climbing graph is refused whole, asking
/// for eleven, before anything runs, while its plan without the climb counts
/// seven.
#[test]
fn a_climbing_network_counts_the_jobs_its_climb_can_add() {
    let network = |climb: bool| {
        json!({"network": {
            "climb": climb,
            "level": {"method": {"method": "RHF", "basis": "STO-3G"}},
            "species": [
                {"name": "H2", "mol": {"geom": "H 0 0 0\nH 0 0 0.71\n"}},
                {"name": "Li2", "mol": {"geom": "Li 0 0 0\nLi 0 0 2.70\n"}},
                {"name": "LiH", "mol": {"geom": "Li 0 0 0\nH 0 0 1.51\n"}}
            ],
            "reactions": [{"name": "r1", "reactants": ["H2", "Li2"], "products": ["LiH", "LiH"],
                           "target": "1 Ha"}]
        }})
    };
    let s = surface(
        Limits {
            session_jobs: Some(10),
            ..Limits::default()
        },
        Arc::new(ManualClock::new()),
        None,
    );
    let (refused, is_error) = call(&s, "graph", &json!({"graph": network(true)}));
    assert!(is_error);
    assert_eq!(refused["code"], "GUARDRAIL_JOBS", "{refused}");
    assert_eq!(refused["requested"], 11.0);
    assert!(
        refused["error"]
            .as_str()
            .is_some_and(|m| m.contains("the most its climb can add")),
        "{refused}"
    );
    let (session, _) = call(&s, "session", &json!({}));
    assert_eq!(session["usage"]["jobs"], 0, "nothing was counted");
    let (plan, is_error) = call(&s, "graph", &json!({"graph": network(false), "plan": true}));
    assert!(!is_error, "{plan}");
    assert_eq!(plan["steps"].as_array().map(Vec::len), Some(7));
    assert!(plan.get("climb_jobs").is_none());
}
