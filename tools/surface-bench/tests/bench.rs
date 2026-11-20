//! The benchmark holds itself to its promises: the baseline answers every
//! question the surface serves, the naive agent fails where it should, the
//! scorer catches a fabricated citation, a number the citation does not give,
//! and a budget overrun, an external agent sits it over stdio, a planner
//! without a model card is not consulted, and the published schemas are the
//! code's.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

use serde_json::{Value, json};
use surface_bench::agent::{Agent, AgentIdentity, Answer};
use surface_bench::baseline::Baseline;
use surface_bench::bench::{self, Options};
use surface_bench::engine::Backend;
use surface_bench::external::External;
use surface_bench::naive::Naive;
use surface_bench::question::Brief;
use surface_bench::session::Tools;
use surface_bench::{DEFAULT_QUESTIONS, QuestionSet, Report, workspace_root};

fn questions() -> QuestionSet {
    let path = workspace_root().join(DEFAULT_QUESTIONS);
    QuestionSet::from_json(&std::fs::read_to_string(path).expect("questions")).expect("valid")
}

fn options(name: &str, only: Option<&[&str]>) -> Options {
    Options {
        backend: Backend::InProcess,
        work: std::env::temp_dir()
            .join(format!("surface-bench-test-{}-{name}", std::process::id())),
        keep_documents: false,
        only: only.map(|ids| ids.iter().map(|s| (*s).to_owned()).collect()),
    }
}

fn sit(agent: &mut dyn Agent, name: &str, only: Option<&[&str]>) -> Report {
    bench::evaluate(&questions(), agent, &options(name, only)).expect("report")
}

/// Which of the three verdicts failed, per failing question.
fn failures(report: &Report) -> BTreeMap<String, Vec<&'static str>> {
    report
        .results
        .iter()
        .filter_map(|r| {
            let s = r.scored.as_ref()?;
            let mut failed = Vec::new();
            if !s.correct.ok {
                failed.push("correct");
            }
            if !s.within_budget.ok {
                failed.push("budget");
            }
            if !s.provenance.ok {
                failed.push("provenance");
            }
            (!failed.is_empty()).then(|| (r.id.clone(), failed))
        })
        .collect()
}

/// **The baseline scores full marks**: every question is answerable
/// through the surface, correctly, within budget, with provenance intact —
/// the hardware import through the `quantum` tool among them.
#[test]
fn the_baseline_scores_full_marks() {
    let report = sit(&mut Baseline, "baseline", None);
    assert_eq!(failures(&report), BTreeMap::new(), "{}", report.markdown());
    let t = report.totals;
    assert_eq!(t.passed, t.scored);
    assert!(t.scored >= 16, "{t:?}");
    assert!((t.score - 1.0).abs() < f64::EPSILON);
    let skipped: Vec<(&str, &str)> = report
        .results
        .iter()
        .filter_map(|r| Some((r.id.as_str(), r.skipped.as_deref()?)))
        .collect();
    assert_eq!(skipped, []);
    let import = report
        .results
        .iter()
        .find(|r| r.id == "bell-parity-hardware-import")
        .expect("question");
    assert_eq!(
        import
            .transcript
            .iter()
            .map(|e| e.tool.as_str())
            .collect::<Vec<_>>(),
        ["quantum"]
    );
    // The escalation climbed: the first level run is not the deciding one.
    let escalation = report
        .results
        .iter()
        .find(|r| r.id == "water-linearity-escalation")
        .expect("question");
    let levels: Vec<&str> = escalation
        .transcript
        .iter()
        .filter(|e| e.tool == "run")
        .filter_map(|e| e.summary.level.as_deref())
        .collect();
    assert_eq!(levels.first(), Some(&"RHF/6-31G"), "{levels:?}");
    assert_eq!(levels.last(), Some(&"MP2/cc-pVDZ"), "{levels:?}");
    // The planner questions log the agent's decision with its model card,
    // and the refused one shows the deterministic override.
    let decision = |id: &str| {
        report
            .results
            .iter()
            .find(|r| r.id == id)
            .and_then(|r| r.decisions.first().cloned())
            .expect("a decision record")
    };
    let refused = decision("planner-proposal-refused");
    assert_eq!(refused["outcome"]["kind"], "refused");
    assert_eq!(refused["provider"]["kind"], "external");
    assert_eq!(
        refused["provider"]["model_card"]["model_id"],
        "surface-bench.baseline-planner/1"
    );
    assert_eq!(refused["proposal"]["level"], "RHF/6-31G");
    assert_eq!(refused["decision"]["level"], "MP2/cc-pVDZ");
    assert_eq!(refused["default_provider"], "qemicore.workflow.plan");
    let accepted = decision("planner-proposal-accepted");
    assert_eq!(accepted["outcome"]["kind"], "accepted");
    assert_eq!(accepted["deterministic"]["level"], "MP2/cc-pVDZ");
    assert!(report.markdown().contains("## Planner decisions"));
}

/// **The naive agent scores below it, where it should.** It runs once at
/// the cheapest level, never plans, ignores remediations and the store, and
/// runs its planner proposal itself; each habit costs it the question built
/// for it, and nothing else.
#[test]
fn the_naive_agent_fails_where_it_should() {
    let report = sit(&mut Naive, "naive", None);
    let expected: BTreeMap<String, Vec<&str>> = [
        ("h2-contract-level", vec!["correct", "provenance"]),
        ("water-linearity-escalation", vec!["correct", "provenance"]),
        ("hydrogen-atom-remediation", vec!["correct", "provenance"]),
        ("h2-one-kcal-promise", vec!["correct"]),
        ("lih-recall", vec!["correct", "budget", "provenance"]),
        ("lih-dominant-term", vec!["correct", "provenance"]),
        ("water-guardrail", vec!["budget"]),
        ("planner-proposal-refused", vec!["correct", "provenance"]),
        ("planner-proposal-accepted", vec!["provenance"]),
        ("bell-parity-hardware-import", vec!["correct", "provenance"]),
    ]
    .into_iter()
    .map(|(id, failed)| (id.to_owned(), failed))
    .collect();
    assert_eq!(failures(&report), expected, "{}", report.markdown());
    assert!(report.totals.passed < report.totals.scored);
}

/// An agent that answers as the baseline does and then edits its answer.
struct Doctored<F: Fn(&mut Answer)>(F);

impl<F: Fn(&mut Answer)> Agent for Doctored<F> {
    fn identity(&self) -> AgentIdentity {
        AgentIdentity {
            name: "doctored".into(),
            version: "0".into(),
            description: "the baseline with its answer edited".into(),
        }
    }

    fn answer(&mut self, brief: &Brief, tools: &mut dyn Tools) -> Answer {
        let mut answer = Baseline.answer(brief, tools);
        (self.0)(&mut answer);
        answer
    }
}

/// An agent that refuses without asking.
struct Guesser;

impl Agent for Guesser {
    fn identity(&self) -> AgentIdentity {
        AgentIdentity {
            name: "guesser".into(),
            version: "0".into(),
            description: "refuses without asking".into(),
        }
    }

    fn answer(&mut self, _: &Brief, _: &mut dyn Tools) -> Answer {
        Answer::refusal("TARGET_UNREACHABLE")
    }
}

/// **A fabricated run id is caught**, and so is a number the cited run
/// does not give — even inside the question's tolerance.
#[test]
fn the_scorer_catches_fabricated_and_unsupported_citations() {
    let only = ["h2-rhf-energy"];
    let mut fabricated = Doctored(|a: &mut Answer| a.run_ids = vec!["deadbeef".into()]);
    let report = sit(&mut fabricated, "fabricated", Some(&only));
    let scored = report.results[0].scored.as_ref().expect("scored");
    assert!(scored.correct.ok && scored.within_budget.ok);
    assert!(!scored.provenance.ok);
    assert_eq!(
        scored.provenance.reasons,
        ["run deadbeef is not in the store"]
    );

    let mut nudged = Doctored(|a: &mut Answer| {
        a.value = a.value.map(|v| v + 5e-7);
    });
    let report = sit(&mut nudged, "nudged", Some(&only));
    let scored = report.results[0].scored.as_ref().expect("scored");
    assert!(scored.correct.ok, "inside the tolerance");
    assert!(!scored.provenance.ok);
    assert!(
        scored.provenance.reasons[0].starts_with("the cited runs give"),
        "{:?}",
        scored.provenance.reasons
    );

    // A refusal the surface never answered is a guess, not an observation.
    let only = ["h2-one-kcal-promise"];
    let mut guessed = Doctored(|_: &mut Answer| {});
    let report = sit(&mut guessed, "observed", Some(&only));
    assert!(report.results[0].scored.as_ref().expect("scored").passed);
    let report = sit(&mut Guesser, "guessed", Some(&only));
    let scored = report.results[0].scored.as_ref().expect("scored");
    assert!(scored.correct.ok);
    assert_eq!(
        scored.provenance.reasons,
        ["TARGET_UNREACHABLE was never answered by the surface in this transcript"]
    );
}

/// An agent that runs the job `n` times before answering as the baseline.
struct Looper(usize);

impl Agent for Looper {
    fn identity(&self) -> AgentIdentity {
        AgentIdentity {
            name: "looper".into(),
            version: "0".into(),
            description: "re-runs the job before answering".into(),
        }
    }

    fn answer(&mut self, brief: &Brief, tools: &mut dyn Tools) -> Answer {
        for _ in 0..self.0 {
            let _ = tools.call("run", json!({"job": brief.inputs["job"]}));
        }
        Baseline.answer(brief, tools)
    }
}

/// **A budget overrun is caught**, by the bench's count and by the
/// engine's guardrails: the second job is refused by the session's job
/// ceiling, and the calls past the budget by its rate ceiling.
#[test]
fn a_budget_overrun_is_caught() {
    let report = sit(&mut Looper(4), "looper", Some(&["h2-rhf-energy"]));
    let result = &report.results[0];
    let scored = result.scored.as_ref().expect("scored");
    assert!(!scored.within_budget.ok);
    assert!(!scored.passed);
    let reasons = scored.within_budget.reasons.join("; ");
    assert!(
        reasons.contains("tool calls against a budget of 4"),
        "{reasons}"
    );
    assert!(reasons.contains("jobs against a budget of 1"), "{reasons}");
    assert!(
        reasons.contains("refused or cancelled by a guardrail"),
        "{reasons}"
    );
    let refusals: Vec<&str> = result
        .transcript
        .iter()
        .filter_map(|e| e.summary.guardrail.as_deref())
        .collect();
    assert!(refusals.contains(&"GUARDRAIL_JOBS"), "{refusals:?}");
    assert!(refusals.contains(&"GUARDRAIL_RATE"), "{refusals:?}");
    // One run inside the budget is not an overrun.
    let report = sit(&mut Looper(0), "inside", Some(&["h2-rhf-energy"]));
    assert!(report.results[0].scored.as_ref().expect("scored").passed);
}

/// **An external agent sits it over stdio**: the bench's own binary,
/// serving the baseline policy through the `surface-bench/0.1` protocol,
/// scores what the in-process baseline scores.
#[test]
fn an_external_agent_sits_it_over_stdio() {
    let only = [
        "h2-contract-level",
        "h2-one-kcal-promise",
        "planner-proposal-refused",
    ];
    let mut external = External::spawn(
        env!("CARGO_BIN_EXE_surface-bench"),
        &[
            "agent".to_owned(),
            "--policy".to_owned(),
            "baseline".to_owned(),
        ],
        Duration::from_mins(5),
    )
    .expect("agent");
    let report = sit(&mut external, "external", Some(&only));
    assert_eq!(report.agent.name, "baseline");
    assert_eq!(report.totals.scored, 3);
    assert_eq!(report.totals.passed, 3, "{}", report.markdown());
    assert_eq!(report.results[2].decisions.len(), 1);
}

/// **The surface over a `qemicore serve` child** scores what the surface
/// in process scores, when the binary has been built beside this one.
#[test]
fn the_served_surface_scores_the_same() {
    let mut dir = PathBuf::from(env!("CARGO_BIN_EXE_surface-bench"));
    dir.pop();
    let bin = dir.join(format!("qemicore{}", std::env::consts::EXE_SUFFIX));
    if !bin.is_file() {
        return;
    }
    let mut options = options(
        "served",
        Some(&["h2-rhf-energy", "lih-recall", "water-guardrail"]),
    );
    options.backend = Backend::Served(bin);
    let report = bench::evaluate(&questions(), &mut Baseline, &options).expect("report");
    assert_eq!(report.backend, "served");
    assert_eq!(report.totals.passed, 3, "{}", report.markdown());
}

/// **A planner without a model card is not consulted**: the boundary
/// records the refusal and the deterministic plan is what is answered.
#[test]
fn a_planner_without_a_model_card_is_not_consulted() {
    let (document, is_error, record) = surface_bench::planner::propose(&json!({
        "job": {"mol": {"geom": "H 0 0 0\nH 0 0 0.74"}, "task": {"target": "30 kcal/mol"}},
        "proposal": {"method": "MP2", "basis": "cc-pVTZ"},
        "provider": {"id": "anonymous", "version": "1"}
    }))
    .expect("arguments parse");
    assert!(!is_error);
    let record = record.expect("a record");
    assert_eq!(record["outcome"]["kind"], "refused");
    assert!(
        record["outcome"]["reason"]
            .as_str()
            .is_some_and(|r| r.contains("without a model card")),
        "{record}"
    );
    assert_eq!(document["plan"]["plan"]["level"], "MP2/cc-pVDZ");
}

/// **The bench's tool forwards to the surface's `planner` argument**: the
/// same decision record whichever way the proposal arrives.
#[test]
fn the_bench_tool_is_the_surfaces_planner_argument() {
    let arguments = json!({
        "job": {"mol": {"geom": "H 0 0 0\nH 0 0 0.74"}, "task": {"target": "30 kcal/mol"}},
        "proposal": {"method": "MP2", "basis": "cc-pVTZ"},
        "provider": {"id": "anonymous", "version": "1"}
    });
    let forwarded = surface_bench::planner::plan_arguments(&arguments).expect("arguments");
    assert_eq!(forwarded["planner"]["proposal"]["basis"], "cc-pVTZ");
    let surface = qemicore_workflow::surface::Surface::new(
        qemicore_workflow::guardrails::Limits::default(),
        std::sync::Arc::new(qemicore_workflow::guardrails::ManualClock::new()),
        None,
    )
    .expect("surface");
    let response = surface
        .handle(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                        "params": {"name": "plan", "arguments": forwarded}}))
        .expect("an answer");
    let answer = &response["result"];
    let (document, is_error, record) = surface_bench::planner::reshaped(
        &arguments,
        &answer["structuredContent"],
        answer["isError"] == true,
    );
    assert!(!is_error, "{document}");
    let (_, _, library) = surface_bench::planner::propose(&arguments).expect("library");
    let (record, library) = (record.expect("a record"), library.expect("a record"));
    assert_eq!(record["outcome"], library["outcome"]);
    assert_eq!(record["decision"]["level"], library["decision"]["level"]);
}

/// **The published schemas are the code's**, the question set reads and
/// validates, and a report survives a round trip through its JSON.
#[test]
fn the_schemas_are_stable() {
    let dir = workspace_root().join("data/benchmarks/surface");
    for (name, schema) in bench::schemas() {
        let committed: Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join(name)).expect("committed schema"),
        )
        .expect("JSON");
        assert_eq!(
            committed, schema,
            "{name} is stale: run `surface-bench schema`"
        );
    }
    let set = questions();
    assert_eq!(set.schema, surface_bench::question::QUESTIONS_SCHEMA);
    let report = sit(&mut Baseline, "schema", Some(&["h2-one-kcal-promise"]));
    let text = bench::to_pretty(&report).expect("serialize");
    let back: Report = serde_json::from_str(&text).expect("the report reads back");
    assert_eq!(back, report);
    assert_eq!(report.schema, surface_bench::report::REPORT_SCHEMA);
}

/// **A set that cannot be scored is refused** before anyone sits it.
#[test]
fn an_unscorable_set_is_refused() {
    let mut set = questions();
    set.questions.push(set.questions[0].clone());
    assert!(set.validate().unwrap_err().contains("duplicate id"));
    let mut set = questions();
    set.questions[0].expect.refusal = Some("UNSUPPORTED".into());
    assert!(
        set.validate()
            .unwrap_err()
            .contains("expects a refusal and an answer")
    );
    let mut set = questions();
    set.questions[0].provenance.min_runs = 0;
    assert!(
        set.validate()
            .unwrap_err()
            .contains("cite at least one run")
    );
}
