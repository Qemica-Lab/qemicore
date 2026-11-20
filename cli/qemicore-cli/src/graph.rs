//! `qemicore graph`: a workflow graph, as a user runs one.
//!
//! A shell around `qemicore::workflow::graph`: argument parsing, the file
//! reads and atomic writes, and the choice of what to print. Everything a
//! graph *is* — the checks, the identity, the order, the store — lives in the
//! library, so the Python bindings and a third-party caller run the same
//! graph this command does.
//!
//! A graph run through a store leaves its document there as well, so
//! `graph --db <file.qdb> --id <graph-id>` runs it again from the store
//! alone — the document read back and checked to the identity it was
//! recorded under — and gives what running the original file through the
//! same store gives.
//!
//! Three more doors onto the same documents, each reached from the command
//! that already answers that kind of question: `plan --graph <file>` prices a
//! graph without running it, `explain --db <file> --graph <id>` shows a
//! recorded graph the way `explain --run` shows a run, and
//! `query --db <file> --graphs` lists the recorded ones. The served
//! interface's `graph` tool (`qemicore serve`) answers with the same
//! document this command prints.

use std::path::PathBuf;
use std::sync::Arc;

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::report::markdown::graph as report;
use qemicore::common::schema::graph::{GraphResult, GraphSpec};
use qemicore::common::schema::result::Status;
use qemicore::workflow::graph;

use crate::{DEFAULT_MEMORY_GIB, JsonlProgress, exit_for, flag_value, guard, memory_ceiling};

/// The command's lines of `qemicore help`.
pub(crate) const USAGE: &str =
    "  qemicore graph <graph.toml|graph.json> [--db <file.qdb>] [--output <out.json>]
                 [--report <out.md>] [--plan] [--memory-gib <N>] [--id <graph-id>]
                            run a workflow graph: [[step]] jobs that read each
                            other's results, a [network] of species and
                            reactions, the [stationary] barrier workflow, or
                            the [vibronic] band between two ground states.
                            Every step is an ordinary job with an ordinary run
                            id, taken through the store when --db (or --store)
                            names one, where the graph result and its document
                            are recorded as well; --id in place of the file
                            runs a recorded graph again from the store alone.
                            --plan (or `plan --graph <file>`) prices the steps
                            without running them; `explain --db <f> --graph
                            <id>` shows a recorded graph and `query --db <f>
                            --graphs` lists them. Served as the `graph` tool of
                            `qemicore serve`. Exits 1 when a step failed
";

fn argv(message: String) -> QError {
    QError::InvalidInput {
        field: "argv".into(),
        message,
    }
}

fn read_graph(path: &PathBuf) -> Result<GraphSpec, QError> {
    let text =
        std::fs::read_to_string(path).map_err(|e| QError::io(path.display().to_string(), &e))?;
    GraphSpec::from_container(path, &text)
}

fn print_json<T: serde::Serialize>(document: &T) -> std::process::ExitCode {
    match serde_json::to_string_pretty(document) {
        Ok(text) => {
            println!("{text}");
            std::process::ExitCode::SUCCESS
        }
        Err(error) => exit_for(&QError::Internal {
            location: "cli/graph".into(),
            message: format!("a document will not serialize: {error}"),
        }),
    }
}

/// What `qemicore graph` was asked to do.
#[derive(Debug, Default, PartialEq)]
struct GraphArgs {
    file: Option<PathBuf>,
    id: Option<String>,
    db: Option<PathBuf>,
    output: Option<PathBuf>,
    report: Option<PathBuf>,
    cancel_file: Option<PathBuf>,
    memory_gib: u64,
    plan: bool,
    stream_detail: bool,
}

fn parse(args: &[String]) -> Result<GraphArgs, QError> {
    let mut parsed = GraphArgs {
        memory_gib: DEFAULT_MEMORY_GIB,
        ..GraphArgs::default()
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--plan" => parsed.plan = true,
            "--db" | "--store" => {
                parsed.db = Some(PathBuf::from(flag_value(args, &mut i, "--db")?));
            }
            "--id" => parsed.id = Some(flag_value(args, &mut i, "--id")?.to_owned()),
            "--graph" | "--request" | "-r" => {
                parsed.file = Some(PathBuf::from(flag_value(args, &mut i, "--graph")?));
            }
            "--output" | "-o" => {
                parsed.output = Some(PathBuf::from(flag_value(args, &mut i, "--output")?));
            }
            "--report" => {
                parsed.report = Some(PathBuf::from(flag_value(args, &mut i, "--report")?));
            }
            "--cancel-file" => {
                parsed.cancel_file =
                    Some(PathBuf::from(flag_value(args, &mut i, "--cancel-file")?));
            }
            "--memory-gib" => {
                parsed.memory_gib = memory_ceiling(flag_value(args, &mut i, "--memory-gib")?)?;
            }
            "--stream" => {
                parsed.stream_detail = match flag_value(args, &mut i, "--stream")? {
                    "detail" => true,
                    "basic" => false,
                    other => {
                        return Err(argv(format!(
                            "--stream takes basic or detail; got {other:?}"
                        )));
                    }
                };
            }
            other if other.starts_with("--") => {
                return Err(argv(format!(
                    "unexpected argument {other:?}; graph takes a file or --id, --db, \
                     --output, --report, --plan, --memory-gib, --cancel-file and --stream"
                )));
            }
            file if parsed.file.is_none() => parsed.file = Some(PathBuf::from(file)),
            other => {
                return Err(argv(format!("graph takes one file; {other:?} is a second")));
            }
        }
        i += 1;
    }
    match (&parsed.file, &parsed.id, &parsed.db) {
        (Some(_), Some(_), _) => Err(argv(
            "graph takes a document or the --id of a recorded one, not both".into(),
        )),
        (None, Some(_), None) => Err(argv(
            "--id names a graph recorded in a store: give the store with --db <file.qdb>".into(),
        )),
        (None, None, _) => Err(argv(
            "`graph` needs a graph document: qemicore graph <file.toml|file.json>, or qemicore \
             graph --db <file.qdb> --id <graph-id>"
                .into(),
        )),
        _ => Ok(parsed),
    }
}

fn write_results(parsed: &GraphArgs, result: &GraphResult) -> Result<(), QError> {
    let json = result.to_json()?;
    match &parsed.output {
        Some(path) => crate::write_atomic(path, json.as_bytes())?,
        None => println!("{json}"),
    }
    if let Some(path) = &parsed.report {
        crate::write_atomic(path, report::render(result).as_bytes())?;
    }
    Ok(())
}

/// The graph a command names: its file, or the document recorded in the
/// store under `--id`.
fn named_graph(parsed: &GraphArgs) -> Result<GraphSpec, QError> {
    match (&parsed.file, &parsed.id, &parsed.db) {
        (Some(file), _, _) => read_graph(file),
        (None, Some(id), Some(db)) => {
            let store = qemicore::workflow::store::SqliteStore::open(db)?;
            graph::recorded(&store, id)
        }
        _ => Err(QError::Internal {
            location: "cli/graph".into(),
            message: "the arguments were accepted without a graph".into(),
        }),
    }
}

fn run(parsed: &GraphArgs) -> Result<std::process::ExitCode, QError> {
    let spec = named_graph(parsed)?;
    let ctx = Ctx::new()
        .with_progress(Arc::new(JsonlProgress {
            detail: parsed.stream_detail,
        }))
        .with_memory_limit(parsed.memory_gib.saturating_mul(1 << 30));
    if parsed.plan {
        let document = graph::plan(&ctx, &spec)?;
        if let Some(path) = &parsed.report {
            crate::write_atomic(path, report::render_plan(&document).as_bytes())?;
        }
        return Ok(print_json(&document));
    }
    let _watcher = crate::cancel::watch(&ctx, parsed.cancel_file.clone())?;
    let result = guard("cli/graph", || match &parsed.db {
        Some(db) => {
            let mut store = qemicore::workflow::store::SqliteStore::open(db)?;
            graph::execute_stored(&ctx, &spec, &mut store)
        }
        None => graph::execute(&ctx, &spec, None),
    })?;
    write_results(parsed, &result)?;
    eprintln!(
        "qemicore: graph {} — {} step(s), {} from the store, {} computed, {} failed or blocked",
        result.graph_id,
        result.steps.len(),
        result.cache_hits,
        result.executed,
        result
            .steps
            .iter()
            .filter(|step| step.run_id.is_none() || step.error.is_some())
            .count()
    );
    // Distinguishable from a clean graph without parsing the document, as a
    // campaign with a dead job is; and a cancelled graph exits as a
    // cancelled run does, its document written all the same.
    let cancelled = result.steps.iter().any(|step| {
        step.blocked_by
            .iter()
            .any(|by| by == &format!("[{}]", graph::CANCELLED))
            || matches!(step.error, Some(QError::Cancelled { .. }))
    });
    Ok(if cancelled {
        exit_for(&QError::Cancelled {
            stage: "graph".into(),
        })
    } else if result.status == Status::Fail {
        std::process::ExitCode::from(1)
    } else {
        std::process::ExitCode::SUCCESS
    })
}

/// `graph <file> [--db <file.qdb>] [--output <out.json>] [--report <out.md>]
/// [--plan] [--memory-gib <N>] [--cancel-file <path>] [--stream <mode>]`, or
/// `graph --db <file.qdb> --id <graph-id> ...` for a recorded graph.
pub(crate) fn cmd_graph(args: &[String]) -> std::process::ExitCode {
    match parse(args).and_then(|parsed| run(&parsed)) {
        Ok(code) => code,
        Err(error) => exit_for(&error),
    }
}

/// `plan --graph <file> [--memory-gib <N>]`: the same as `graph <file>
/// --plan`.
pub(crate) fn cmd_plan(args: &[String]) -> std::process::ExitCode {
    let mut forwarded = vec!["--plan".to_owned()];
    forwarded.extend(args.iter().cloned());
    cmd_graph(&forwarded)
}

/// `explain --db <file> --graph <id> [--json] [--mechanism <name>]`: a
/// recorded graph by its id — its report, with `--json` the stored
/// document, and with `--mechanism` the rate-limiting step of one of its
/// network's mechanisms.
pub(crate) fn cmd_explain(args: &[String]) -> std::process::ExitCode {
    let (mut db, mut id, mut mechanism, mut as_json) = (None, None, None, false);
    let mut i = 0;
    while i < args.len() {
        let parsed = match args[i].as_str() {
            "--json" => {
                as_json = true;
                Ok(())
            }
            "--db" => flag_value(args, &mut i, "--db").map(|v| db = Some(PathBuf::from(v))),
            "--graph" => flag_value(args, &mut i, "--graph").map(|v| id = Some(v.to_owned())),
            "--mechanism" => {
                flag_value(args, &mut i, "--mechanism").map(|v| mechanism = Some(v.to_owned()))
            }
            other => Err(argv(format!(
                "unexpected argument {other:?}; explain --graph takes --db, --graph, \
                 --mechanism and --json"
            ))),
        };
        if let Err(error) = parsed {
            return exit_for(&error);
        }
        i += 1;
    }
    let (Some(db), Some(id)) = (db, id) else {
        return exit_for(&argv(
            "explain needs --db <file.qdb> and --graph <id>".into(),
        ));
    };
    let found = match graph::store::find(&db, &id) {
        Ok(Some(found)) => found,
        Ok(None) => {
            return exit_for(&QError::InvalidInput {
                field: "--graph".into(),
                message: format!(
                    "no recorded graph with id {id:?} in {}; `qemicore query --db <file> \
                     --graphs` lists them",
                    db.display()
                ),
            });
        }
        Err(error) => return exit_for(&error),
    };
    if let Some(name) = mechanism {
        let Some(limiting) = found
            .network
            .as_ref()
            .and_then(|network| network.rate_limiting(&name))
        else {
            return exit_for(&QError::InvalidInput {
                field: "--mechanism".into(),
                message: format!(
                    "graph {id:?} reports no rate-limiting step for a mechanism {name:?}: it \
                     declares none of that name, or a step the mechanism reads failed"
                ),
            });
        };
        return print_json(limiting);
    }
    if as_json {
        return print_json(&found);
    }
    println!("{}", report::render(&found));
    std::process::ExitCode::SUCCESS
}

/// `query --db <file> --graphs`: the recorded graphs, one JSON object per
/// line, most recent first.
pub(crate) fn cmd_query(args: &[String]) -> std::process::ExitCode {
    let mut db = None;
    let mut i = 0;
    while i < args.len() {
        let parsed = match args[i].as_str() {
            "--graphs" | "--json" => Ok(()),
            "--db" => flag_value(args, &mut i, "--db").map(|v| db = Some(PathBuf::from(v))),
            other => Err(argv(format!(
                "unexpected argument {other:?}; query --graphs takes --db and --json"
            ))),
        };
        if let Err(error) = parsed {
            return exit_for(&error);
        }
        i += 1;
    }
    let Some(db) = db else {
        return exit_for(&argv("query needs --db <file.qdb>".into()));
    };
    match graph::store::list(&db) {
        Ok(rows) => {
            for row in &rows {
                match serde_json::to_string(row) {
                    Ok(line) => println!("{line}"),
                    Err(error) => {
                        return exit_for(&QError::Internal {
                            location: "cli/graph".into(),
                            message: format!("a row will not serialize: {error}"),
                        });
                    }
                }
            }
            std::process::ExitCode::SUCCESS
        }
        Err(error) => exit_for(&error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(line: &str) -> Vec<String> {
        line.split_whitespace().map(str::to_owned).collect()
    }

    #[test]
    fn the_file_is_positional_or_flagged_and_given_once() {
        let positional = parse(&args("g.toml --db s.qdb --plan")).expect("parses");
        assert_eq!(positional.file, Some(PathBuf::from("g.toml")));
        assert_eq!(positional.db, Some(PathBuf::from("s.qdb")));
        assert!(positional.plan);
        assert_eq!(positional.memory_gib, DEFAULT_MEMORY_GIB);
        let flagged = parse(&args("--graph g.json --memory-gib 2")).expect("parses");
        assert_eq!(flagged.file, Some(PathBuf::from("g.json")));
        assert_eq!(flagged.memory_gib, 2);
        let recorded = parse(&args("--store s.qdb --id 0123abcd --plan")).expect("parses");
        assert_eq!(recorded.file, None);
        assert_eq!(recorded.id.as_deref(), Some("0123abcd"));
        assert_eq!(recorded.db, Some(PathBuf::from("s.qdb")));
        for refused in [
            "",
            "a.toml b.toml",
            "a.toml --nope",
            "a.toml --db",
            "a.toml --memory-gib 0",
            "--id 0123abcd",
            "a.toml --db s.qdb --id 0123abcd",
            "--db s.qdb --id",
        ] {
            let error = parse(&args(refused)).expect_err(refused);
            assert_eq!(error.code(), "INVALID_INPUT", "{refused}");
        }
    }
}
