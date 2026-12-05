//! The agent surface's documents held to their sources:
//! the warning catalogue to the code that raises warnings, the structured
//! manual to the build, and the uncertainty report a plan gives to the one
//! its result gives.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use qemicore::workflow::explain::{self, WARNING_CODES};
use qemicore::workflow::guardrails::{GUARDRAIL_CODES, Limits, ManualClock};
use qemicore::workflow::surface::Surface;
use serde_json::{Value, json};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("readable source tree") {
        let path = entry.expect("entry").path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// Every `"UPPER_SNAKE"` string literal in a source text.
fn screaming_literals(text: &str, out: &mut BTreeSet<String>) {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            let start = i + 1;
            let mut j = start;
            while j < bytes.len()
                && (bytes[j].is_ascii_uppercase() || bytes[j].is_ascii_digit() || bytes[j] == b'_')
            {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'"' && j > start {
                let word = &text[start..j];
                if word.contains('_')
                    && word.starts_with(|c: char| c.is_ascii_uppercase())
                    && !word.ends_with('_')
                {
                    out.insert(word.to_owned());
                }
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
}

/// Upper-snake literals in the workflow crate that are not codes at all.
const NOT_CODES: &[&str] = &[
    "CARGO_MANIFEST_DIR",
    "CARGO_PKG_LICENSE",
    "CARGO_PKG_VERSION",
    "DEFAULT_FAILURE_PROBABILITY",
    "DEFAULT_OPTIMIZATION_STEPS",
    "DEFAULT_THRESHOLD",
    "DEFAULT_TOLERANCE",
    // The trigger the uncertainty report's ways through carry.
    "DOMINANT_TERM",
    "FRAC_1_SQRT_2",
    "MAX_FUNCTIONS",
    "MAX_ORBITALS",
    "MAX_TERMS",
    "NOISE_FLOOR",
    // Environment variables a batch script reads or sets
    // (`qemicore_workflow::scheduler`).
    "PBS_ARRAYID",
    "PBS_ARRAY_INDEX",
    "PBS_JOBID",
    "RAYON_NUM_THREADS",
    "SLURM_ARRAY_TASK_ID",
    // The environment variable distributed workers and coordinators read.
    "QEMICORE_DIST_TOKEN",
    // `rename_all` spellings the structured manual's schema reader handles.
    "SCREAMING_SNAKE_CASE",
    // Fixtures of tests inside the crate.
    "DIFFERENT_NATIVE_WARNING",
    "NO_SUCH_CODE",
    // Slurm's job states, as `squeue` spells them (`scheduler`).
    "BOOT_FAIL",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "REQUEUE_HOLD",
    "RESV_DEL_HOLD",
    "SPECIAL_EXIT",
    "STAGE_OUT",
];

/// **The warning catalogue is complete and nothing in it is dead.** Every
/// upper-snake literal in `crates/qemicore-workflow/src` is an error code, a
/// guardrail code, a catalogued warning, or on the short list of literals that
/// are not codes; and every catalogued warning is still raised somewhere in
/// the workspace's library crates (a few are built by `qemicore-mol` or
/// `qemicore-opt` and attached by the workflow).
#[test]
fn every_warning_code_raised_is_catalogued_and_every_entry_is_raised() {
    let workflow = root().join("crates/qemicore-workflow/src");
    let mut files = Vec::new();
    rust_files(&workflow, &mut files);
    let mut literals = BTreeSet::new();
    for file in &files {
        screaming_literals(
            &std::fs::read_to_string(file).expect("utf-8"),
            &mut literals,
        );
    }
    let errors: BTreeSet<String> = qemicore::workflow::code_catalogue_document()
        .codes
        .into_iter()
        .map(|entry| entry.code)
        .collect();
    let warnings: BTreeSet<&str> = WARNING_CODES.iter().map(|entry| entry.code).collect();
    let guardrails: BTreeSet<&str> = GUARDRAIL_CODES.iter().map(|(code, _, _)| *code).collect();
    let missing: Vec<&String> = literals
        .iter()
        .filter(|word| {
            !errors.contains(*word)
                && !warnings.contains(word.as_str())
                && !guardrails.contains(word.as_str())
                && !NOT_CODES.contains(&word.as_str())
        })
        .collect();
    assert!(
        missing.is_empty(),
        "codes raised in qemicore-workflow with no entry in explain/warnings.rs (or, if not a \
         code, in this test's NOT_CODES): {missing:?}"
    );

    let mut everywhere = BTreeSet::new();
    let mut files = Vec::new();
    rust_files(&root().join("crates"), &mut files);
    for file in files.iter().filter(|f| !f.ends_with("explain/warnings.rs")) {
        screaming_literals(
            &std::fs::read_to_string(file).expect("utf-8"),
            &mut everywhere,
        );
    }
    let dead: Vec<&&str> = warnings
        .iter()
        .filter(|code| !everywhere.contains(**code))
        .collect();
    assert!(
        dead.is_empty(),
        "catalogued warnings no crate raises: {dead:?}"
    );
}

#[test]
fn every_catalogued_code_is_explained() {
    for entry in qemicore::workflow::code_catalogue_document().codes {
        let explained = explain::explain_code(&entry.code).expect("an error code");
        assert_eq!(explained.exit_code, Some(entry.exit_code));
        assert!(!explained.raised_when.is_empty());
    }
    for entry in WARNING_CODES {
        let explained = explain::explain_code(entry.code).expect("a warning");
        assert!(!explained.meaning.is_empty() && !explained.raised_when.is_empty());
    }
    // A code both an error and a warning is answered as both.
    let both = explain::explain_code("SCF_UNSTABLE").expect("both");
    assert_eq!(both.kind, explain::CodeKind::Error);
    assert_eq!(
        both.also.as_ref().map(|w| w.kind),
        Some(explain::CodeKind::Warning)
    );
}

fn binary() -> Option<PathBuf> {
    let mut dir = std::env::current_exe().ok()?;
    dir.pop();
    dir.pop();
    let path = dir.join(format!("qemicore{}", std::env::consts::EXE_SUFFIX));
    path.is_file().then_some(path)
}

/// **The committed structured manual is the build's.** `qemicore manual
/// --check` re-renders it and byte-compares, as `codes --check` does for the
/// error catalogue; and the served `manual` tool gives the same document.
#[test]
fn the_structured_manual_is_in_sync_and_served() {
    let Some(bin) = binary() else { return };
    let committed = root().join("doc/qemicore-manual.json");
    let check = Command::new(&bin)
        .args(["manual", "--check"])
        .arg(&committed)
        .output()
        .expect("run");
    assert!(
        check.status.success(),
        "{}\nregenerate with: cargo run -q -p qemicore-cli -- manual --json > doc/qemicore-manual.json",
        String::from_utf8_lossy(&check.stderr)
    );
    let printed = Command::new(&bin)
        .args(["manual", "--json"])
        .output()
        .expect("run");
    let document: Value = serde_json::from_slice(&printed.stdout).expect("json");
    assert_eq!(document["schema"], "manual/0.1");
    for section in ["commands", "tools", "job_fields", "methods", "codes"] {
        assert!(
            document[section].as_array().is_some_and(|a| !a.is_empty()),
            "{section}"
        );
    }
    let commands: Vec<&str> = document["commands"]
        .as_array()
        .expect("commands")
        .iter()
        .filter_map(|c| c["name"].as_str())
        .collect();
    for name in [
        "run",
        "plan",
        "serve",
        "query",
        "explain",
        "manual",
        "capabilities",
        "codes",
    ] {
        assert!(commands.contains(&name), "{name} missing from {commands:?}");
    }
    let tools: Vec<&str> = document["tools"]
        .as_array()
        .expect("tools")
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert_eq!(
        tools,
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
    let codes: BTreeSet<&str> = document["codes"]
        .as_array()
        .expect("codes")
        .iter()
        .filter_map(|c| c["code"].as_str())
        .collect();
    for entry in WARNING_CODES {
        assert!(codes.contains(entry.code), "{}", entry.code);
    }
    for (code, _, _) in GUARDRAIL_CODES {
        assert!(codes.contains(code), "{code}");
    }
    let serve = Command::new(&bin)
        .arg("explain")
        .args(["--code", "GUARDRAIL_RATE"])
        .output()
        .expect("run");
    let explained: Value = serde_json::from_slice(&serve.stdout).expect("json");
    assert_eq!(explained["kind"], "guardrail");
}

fn call(surface: &Surface, name: &str, arguments: &Value) -> Value {
    let response = surface
        .handle(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                        "params": {"name": name, "arguments": arguments}}))
        .expect("answered");
    response["result"]["structuredContent"].clone()
}

/// **The plan's uncertainty report is the result's.** The contract's
/// relative-energy section and the applicability verdict are computed before
/// the run and come out the same after it; the dominant term is the one the
/// store indexes, so `query --dominant` agrees with the report.
#[test]
fn the_plan_and_the_result_give_the_same_uncertainty_report() {
    let dir = std::env::temp_dir().join(format!("qemicore-agent-surface-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    let db = dir.join("surface.qdb");
    let _ = std::fs::remove_file(&db);
    let surface = Surface::new(
        Limits::default(),
        Arc::new(ManualClock::new()),
        Some(db.clone()),
    )
    .expect("surface");
    let cases = [
        // Inside the W4-11 geometry envelope: unverified, not out of
        // distribution.
        (
            json!({"mol": {"geom": "H 0 0 -1.064\nC 0 0 0\nN 0 0 1.156"},
                   "task": {"target": "80 kcal/mol", "experiment": "surface"}}),
            "unverified",
        ),
        // A C-N distance far outside it: the reference rung's held-out model
        // is out of distribution for this geometry.
        (
            json!({"mol": {"geom": "H 0 0 -1.064\nC 0 0 0\nN 0 0 2.1"},
                   "task": {"target": "80 kcal/mol", "experiment": "surface"}}),
            "out_of_distribution",
        ),
        // A pinned MP2 job: the absolute term's full-CI model, outside its
        // fitted sizes for water.
        (
            json!({"mol": {"geom": "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692"},
                   "method": {"method": "MP2", "basis": "cc-pVDZ"},
                   "task": {"experiment": "surface"}}),
            "out_of_distribution",
        ),
    ];
    for (job, verdict) in cases {
        let plan = call(&surface, "plan", &json!({"job": job}));
        let run = call(&surface, "run", &json!({"job": job}));
        let before = &plan["uncertainty_report"];
        let after = &run["uncertainty_report"];
        assert_eq!(before["applicability"]["verdict"], verdict, "{before}");
        assert_eq!(before["applicability"], after["applicability"], "{job}");
        assert_eq!(before["relative"], after["relative"], "{job}");
        if let Some(dominant) = after["absolute"]["dominant"]["kind"].as_str() {
            let rows = call(
                &surface,
                "query",
                &json!({"experiment": "surface", "dominant": dominant}),
            );
            assert!(
                rows["results"]
                    .as_array()
                    .expect("rows")
                    .iter()
                    .any(|r| r["run_id"] == run["run"]["id"]),
                "the store's dominant column agrees with the report"
            );
        }
        let explained = call(&surface, "explain", &json!({"run_id": run["run"]["id"]}));
        assert_eq!(explained["schema"], "explain-run/0.1");
        assert_eq!(explained["asked"]["experiment"], "surface");
        assert_eq!(explained["uncertainty"], *after);
    }
    // Insertion sequence: the rows come back with it and `after` filters on it.
    let rows = call(&surface, "query", &json!({"experiment": "surface"}));
    let mut sequences: Vec<i64> = rows["results"]
        .as_array()
        .expect("rows")
        .iter()
        .filter_map(|r| r["sequence"].as_i64())
        .collect();
    sequences.sort_unstable();
    assert_eq!(sequences.len(), 3);
    let later = call(&surface, "query", &json!({"after": sequences[0]}));
    assert_eq!(later["count"], 2);
    let with_answer = call(&surface, "query", &json!({"has_block": "answer"}));
    assert_eq!(with_answer["count"], 0);
    let _ = std::fs::remove_file(&db);
    let _ = std::fs::remove_dir(&dir);
}
