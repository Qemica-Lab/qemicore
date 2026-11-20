//! `qemicore graph`, as a user types it.
//!
//! The library holds what a graph computes; this file holds that the
//! command line reaches it: a TOML graph runs through a store, a second run
//! is served from it, the recorded graph and each of its steps are found
//! again by their ids, the plan is priced without running, a failed step is
//! an exit code, and a mechanism's rate-limiting step is one command.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

fn scratch(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "qemicore-graph-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&root).unwrap();
    root
}

fn qemicore(root: &Path, line: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_qemicore"))
        .current_dir(root)
        .env_clear()
        .env("PATH", root.join("no-executables"))
        .env("RAYON_NUM_THREADS", "2")
        .args(line.split_whitespace())
        .output()
        .unwrap()
}

fn code(output: &Output) -> i32 {
    output.status.code().expect("exited")
}

fn stdout(output: &Output) -> String {
    String::from_utf8(output.stdout.clone()).unwrap()
}

fn stderr(output: &Output) -> String {
    String::from_utf8(output.stderr.clone()).unwrap()
}

fn read_json(path: &Path) -> Value {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_slice(&bytes).unwrap()
}

const CHAIN: &str = r#"
[defaults.method]
method = "RHF"
basis = "STO-3G"

[[step]]
name = "opt"
[step.mol]
geom = "H 0 0 0\nH 0 0 0.80\n"
[step.task]
prop = "optimize"

[[step]]
name = "freq"
geometry_from = "opt"
[step.task]
prop = "frequencies"

[[step]]
name = "sp"
geometry_from = "opt"
[step.task]
prop = "energy"
[step.method]
method = "RHF"
basis = "6-31G"
"#;

/// The steps of a graph result with what varies between runs removed.
fn steady(document: &Value) -> Vec<Value> {
    document["steps"]
        .as_array()
        .expect("steps")
        .iter()
        .map(|step| {
            let mut step = step.clone();
            step.as_object_mut().unwrap().remove("wall_seconds");
            step.as_object_mut().unwrap().remove("cached");
            step
        })
        .collect()
}

#[test]
fn a_toml_graph_runs_through_a_store_and_is_found_again() {
    let root = scratch("chain");
    std::fs::write(root.join("chain.toml"), CHAIN).unwrap();

    let first = qemicore(
        &root,
        "graph chain.toml --db store.qdb --output first.json --report first.md",
    );
    assert_eq!(code(&first), 0, "{}", stderr(&first));
    assert!(stderr(&first).contains("3 step(s), 0 from the store, 3 computed"));
    let document = read_json(&root.join("first.json"));
    assert_eq!(document["schema"], "graph-result/0.1");
    assert_eq!(document["status"], "ok");
    assert_eq!(document["order"], serde_json::json!(["opt", "freq", "sp"]));
    let id = document["graph_id"].as_str().expect("an id").to_owned();
    let report = std::fs::read_to_string(root.join("first.md")).unwrap();
    assert!(report.contains(&format!("# Workflow graph `{id}`")));
    assert!(report.contains("| `freq` | frequencies | ok |"));

    // Again: every step is served from the store, and nothing else moves.
    let second = qemicore(
        &root,
        "graph chain.toml --db store.qdb --output second.json",
    );
    assert_eq!(code(&second), 0, "{}", stderr(&second));
    assert!(stderr(&second).contains("3 from the store, 0 computed"));
    let again = read_json(&root.join("second.json"));
    assert_eq!(steady(&again), steady(&document));
    assert_eq!(again["cache_hits"], 3);

    // The recorded graph, by its id: the document, the report, the listing.
    let explained = qemicore(
        &root,
        &format!("explain --db store.qdb --graph {id} --json"),
    );
    assert_eq!(code(&explained), 0, "{}", stderr(&explained));
    let recorded: Value = serde_json::from_str(&stdout(&explained)).unwrap();
    assert_eq!(recorded, again);
    let shown = qemicore(&root, &format!("explain --db store.qdb --graph {id}"));
    assert!(stdout(&shown).contains("## Steps"));
    let listed = qemicore(&root, "query --db store.qdb --graphs");
    let rows: Vec<Value> = stdout(&listed)
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["graph_id"], id.as_str());
    assert_eq!(rows[0]["steps"], 3);

    // Every step is a calculation `explain --run` finds, and its job, run
    // alone through the same store, is a cache hit under the same run id.
    for step in document["steps"].as_array().unwrap() {
        let run = step["run_id"].as_str().expect("a run id");
        let found = qemicore(&root, &format!("explain --db store.qdb --run {run} --json"));
        assert_eq!(code(&found), 0, "{}", stderr(&found));
        let name = step["name"].as_str().unwrap();
        std::fs::write(
            root.join(format!("{name}.json")),
            serde_json::to_vec(&step["job"]).unwrap(),
        )
        .unwrap();
        let alone = qemicore(
            &root,
            &format!("run -r {name}.json -o {name}.out.json --store store.qdb"),
        );
        assert_eq!(code(&alone), 0, "{}", stderr(&alone));
        let result = read_json(&root.join(format!("{name}.out.json")));
        assert_eq!(result["run"]["id"], run);
        assert_eq!(result["run"]["cached"], true);
    }

    // The plan, by either door, without a store and without running.
    let planned = qemicore(&root, "plan --graph chain.toml");
    assert_eq!(code(&planned), 0, "{}", stderr(&planned));
    let plan: Value = serde_json::from_str(&stdout(&planned)).unwrap();
    assert_eq!(plan["schema"], "graph-plan/0.1");
    assert_eq!(plan["graph_id"], id.as_str());
    assert_eq!(plan["steps"].as_array().unwrap().len(), 3);
    assert_eq!(plan["steps"][0]["run_id"], document["steps"][0]["run_id"]);
    assert_eq!(plan["steps"][1]["stand_in"], true);
    let flagged = qemicore(&root, "graph chain.toml --plan");
    assert_eq!(stdout(&flagged), stdout(&planned));
    // A graph run with no store writes its result to standard output.
    let bare = qemicore(&root, "graph chain.toml");
    assert_eq!(code(&bare), 0, "{}", stderr(&bare));
    let printed: Value = serde_json::from_str(&stdout(&bare)).unwrap();
    assert_eq!(printed["graph_id"], id.as_str());
    assert_eq!(printed["executed"], 3);
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_failed_step_is_an_exit_code_and_a_bad_graph_is_refused() {
    let root = scratch("fail");
    std::fs::write(
        root.join("bad.json"),
        r#"{"defaults":{"method":{"method":"RHF","basis":"STO-3G"}},
            "step":[
              {"name":"bad","mol":{"geom":"O 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469"},
               "task":{"prop":"optimize"},"engine":{"max_iterations":1,"guess":"core"}},
              {"name":"freq","geometry_from":"bad","task":{"prop":"frequencies"}}]}"#,
    )
    .unwrap();
    let failed = qemicore(&root, "graph bad.json --db store.qdb --output out.json");
    assert_eq!(code(&failed), 1, "{}", stderr(&failed));
    let document = read_json(&root.join("out.json"));
    assert_eq!(document["status"], "fail");
    assert_eq!(document["steps"][0]["error"]["code"], "SCF_NO_CONV");
    assert_eq!(document["steps"][1]["status"], "blocked");
    assert_eq!(
        document["steps"][1]["blocked_by"],
        serde_json::json!(["bad"])
    );
    // A failed graph is recorded: it is the record of what failed.
    let id = document["graph_id"].as_str().unwrap();
    let shown = qemicore(&root, &format!("explain --db store.qdb --graph {id}"));
    assert_eq!(code(&shown), 0);
    assert!(stdout(&shown).contains("blocked by bad") && stdout(&shown).contains("SCF_NO_CONV"));

    std::fs::write(
        root.join("cycle.json"),
        r#"{"step":[{"name":"a","geometry_from":"b","task":{"prop":"optimize"}},
                     {"name":"b","geometry_from":"a","task":{"prop":"optimize"}}]}"#,
    )
    .unwrap();
    for line in [
        "graph cycle.json --db fresh.qdb",
        "plan --graph cycle.json",
        "graph",
        "graph cycle.json --nope",
        "graph missing.json",
        "explain --db store.qdb --graph 00000000",
        &format!("explain --db store.qdb --graph {id} --mechanism none"),
    ] {
        let refused = qemicore(&root, line);
        assert!(code(&refused) > 1, "{line}: {}", stderr(&refused));
        assert!(stderr(&refused).starts_with("qemicore: "), "{line}");
    }
    assert!(stderr(&qemicore(&root, "graph cycle.json")).contains("cycle"));
    // A refused graph ran nothing and recorded nothing.
    assert!(stdout(&qemicore(&root, "query --db fresh.qdb --graphs")).is_empty());
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_mechanism_s_rate_limiting_step_is_one_command() {
    let root = scratch("network");
    std::fs::write(
        root.join("network.toml"),
        r#"
[defaults.method]
method = "RHF"
basis = "STO-3G"

[[network.species]]
name = "HCN"
mol = { geom = "H 0 0 -1.07\nC 0 0 0\nN 0 0 1.16\n" }

[[network.species]]
name = "HNC"
mol = { geom = "H 0 0 2.16\nC 0 0 0\nN 0 0 1.17\n" }

[[network.species]]
name = "TS"
saddle = true
mol = { geom = "H 0.0 1.10 0.25\nC 0.0 0.0 0.0\nN 0.0 0.0 1.19\n" }

[[network.reactions]]
name = "isomerisation"
reactants = ["HCN"]
products = ["HNC"]
saddle = "TS"

[[network.mechanisms]]
name = "path"
steps = ["isomerisation"]
"#,
    )
    .unwrap();
    let ran = qemicore(
        &root,
        "graph network.toml --db store.qdb --output out.json --report out.md",
    );
    assert_eq!(code(&ran), 0, "{}", stderr(&ran));
    let document = read_json(&root.join("out.json"));
    let id = document["graph_id"].as_str().unwrap();
    let reaction = &document["network"]["reactions"][0];
    assert_eq!(reaction["equation"], "HCN -> HNC");
    assert!(reaction["rate"]["constant"]["value"].as_f64().unwrap() > 0.0);
    let asked = qemicore(
        &root,
        &format!("explain --db store.qdb --graph {id} --mechanism path"),
    );
    assert_eq!(code(&asked), 0, "{}", stderr(&asked));
    let limiting: Value = serde_json::from_str(&stdout(&asked)).unwrap();
    assert_eq!(limiting["limiting"]["reaction"], "isomerisation");
    assert_eq!(limiting["limiting"]["resting_state"], "HCN");
    assert_eq!(limiting["decided"], true);
    assert_eq!(
        limiting["limiting"]["span"]["value"],
        reaction["rate"]["free_energy_of_activation"]["value"]
    );
    let report = std::fs::read_to_string(root.join("out.md")).unwrap();
    assert!(report.contains("## Reaction network"));
    assert!(report.contains("the rate-limiting step is `isomerisation`"));
    std::fs::remove_dir_all(&root).unwrap();
}

/// The same graph as [`CHAIN`], as the JSON a served call carries.
const CHAIN_JSON: &str = r#"{"defaults":{"method":{"method":"RHF","basis":"STO-3G"}},
  "step":[
    {"name":"opt","mol":{"geom":"H 0 0 0\nH 0 0 0.80\n"},"task":{"prop":"optimize"}},
    {"name":"freq","geometry_from":"opt","task":{"prop":"frequencies"}},
    {"name":"sp","geometry_from":"opt","task":{"prop":"energy"},
     "method":{"method":"RHF","basis":"6-31G"}}]}"#;

/// A graph document with the wall times, which vary between runs, removed.
fn without_times(document: &Value) -> Value {
    let mut copy = document.clone();
    copy.as_object_mut().unwrap().remove("wall_seconds");
    for step in copy["steps"].as_array_mut().unwrap() {
        step.as_object_mut().unwrap().remove("wall_seconds");
    }
    copy
}

/// Send `requests` to `qemicore serve` on stdin, one per line, close it, and
/// return the responses that carry an id, in order.
fn serve(root: &Path, args: &str, requests: &[Value]) -> Vec<Value> {
    use std::io::Write as _;
    let mut child = Command::new(env!("CARGO_BIN_EXE_qemicore"))
        .current_dir(root)
        .env_clear()
        .env("PATH", root.join("no-executables"))
        .env("RAYON_NUM_THREADS", "2")
        .arg("serve")
        .args(args.split_whitespace())
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    {
        let mut stdin = child.stdin.take().unwrap();
        for request in requests {
            writeln!(stdin, "{request}").unwrap();
        }
    }
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    stdout(&output)
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .filter(|message| message.get("id").is_some())
        .collect()
}

fn graph_call(id: u64, arguments: &Value) -> Value {
    serde_json::json!({"jsonrpc": "2.0", "id": id, "method": "tools/call",
                       "params": {"name": "graph", "arguments": arguments}})
}

/// **The served `graph` tool answers with what `qemicore graph` prints, and
/// a recorded graph runs again from its store by id, by either door.** Each
/// door runs into a store of its own, so both first runs compute every step
/// and both replays are all cache hits; the documents are equal but for
/// wall times, and the replay is what the original file run through the
/// same store again gives.
#[test]
fn the_served_graph_is_the_command_s_graph_and_runs_again_by_id() {
    let root = scratch("served");
    std::fs::write(root.join("chain.json"), CHAIN_JSON).unwrap();
    let ran = qemicore(&root, "graph chain.json --db cli.qdb --output cli.json");
    assert_eq!(code(&ran), 0, "{}", stderr(&ran));
    let printed = read_json(&root.join("cli.json"));
    let id = printed["graph_id"].as_str().unwrap().to_owned();

    let replayed = qemicore(
        &root,
        &format!("graph --store cli.qdb --id {id} --output replay.json"),
    );
    assert_eq!(code(&replayed), 0, "{}", stderr(&replayed));
    assert!(stderr(&replayed).contains("3 from the store, 0 computed"));
    let replay = read_json(&root.join("replay.json"));
    let again = qemicore(&root, "graph chain.json --db cli.qdb --output again.json");
    assert_eq!(code(&again), 0, "{}", stderr(&again));
    assert_eq!(
        without_times(&replay),
        without_times(&read_json(&root.join("again.json")))
    );
    assert_eq!(steady(&replay), steady(&printed));
    let planned = qemicore(&root, &format!("graph --db cli.qdb --id {id} --plan"));
    assert_eq!(code(&planned), 0, "{}", stderr(&planned));
    let plan: Value = serde_json::from_str(&stdout(&planned)).unwrap();
    let file_plan: Value =
        serde_json::from_str(&stdout(&qemicore(&root, "graph chain.json --plan"))).unwrap();
    assert_eq!(plan, file_plan);

    let graph: Value = serde_json::from_str(CHAIN_JSON).unwrap();
    let answers = serve(
        &root,
        "--store served.qdb",
        &[
            serde_json::json!({"jsonrpc": "2.0", "id": 0, "method": "initialize",
                               "params": {"protocolVersion": "2025-06-18"}}),
            graph_call(1, &serde_json::json!({"graph": graph})),
            graph_call(2, &serde_json::json!({"id": id})),
            graph_call(3, &serde_json::json!({"graph": graph, "plan": true})),
        ],
    );
    assert_eq!(answers.len(), 4, "{answers:?}");
    let served = &answers[1]["result"]["structuredContent"];
    assert_eq!(answers[1]["result"]["isError"], false, "{served}");
    assert_eq!(without_times(served), without_times(&printed));
    let served_replay = &answers[2]["result"]["structuredContent"];
    assert_eq!(without_times(served_replay), without_times(&replay));
    assert_eq!(answers[3]["result"]["structuredContent"], file_plan);

    for line in [
        "graph --id 0123abcd",
        &format!("graph chain.json --db cli.qdb --id {id}"),
        "graph --db cli.qdb --id 00000000",
    ] {
        let refused = qemicore(&root, line);
        assert!(code(&refused) > 1, "{line}: {}", stderr(&refused));
        assert!(stderr(&refused).starts_with("qemicore: "), "{line}");
    }
    std::fs::remove_dir_all(&root).unwrap();
}
