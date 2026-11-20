//! `surface-bench`: sit the tool-surface benchmark, serve a reference
//! policy as an external agent, pin the expected values, write the schemas.
//!
//! ```text
//! surface-bench run    [--questions F] [--agent baseline|naive] [--command PROG ARGS..]
//!                      [--serve QEMICORE] [--out DIR] [--work DIR] [--only ID,ID]
//!                      [--transcripts] [--timeout SECONDS]
//! surface-bench agent  --policy baseline|naive
//! surface-bench pin    [--questions F] [--date YYYY-MM-DD]
//! surface-bench schema [--out DIR]
//! ```
//!
//! `run` writes `surface-bench.json` and `surface-bench.md` into `--out`
//! (default: the working directory) and exits 0 when every scored question
//! passed, 1 otherwise. `--command` takes the rest of the line as the
//! external agent's program and arguments.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use surface_bench::agent::Agent;
use surface_bench::baseline::Baseline;
use surface_bench::bench::{self, Options};
use surface_bench::engine::Backend;
use surface_bench::external::{External, serve_policy};
use surface_bench::naive::Naive;
use surface_bench::{DEFAULT_QUESTIONS, QuestionSet, workspace_root};

fn policy(name: &str) -> Result<Box<dyn Agent>, String> {
    match name {
        "baseline" => Ok(Box::new(Baseline)),
        "naive" => Ok(Box::new(Naive)),
        other => Err(format!("unknown policy {other:?}: baseline or naive")),
    }
}

/// Flags of the form `--name value`, a bare `--transcripts`, and `--command`
/// taking the rest of the line.
struct Flags {
    pairs: Vec<(String, String)>,
    switches: Vec<String>,
    command: Vec<String>,
}

fn flags(args: &[String]) -> Result<Flags, String> {
    let mut out = Flags {
        pairs: Vec::new(),
        switches: Vec::new(),
        command: Vec::new(),
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--command" => {
                out.command = args[i + 1..].to_vec();
                break;
            }
            "--transcripts" => out.switches.push(args[i].clone()),
            flag if flag.starts_with("--") => {
                let value = args.get(i + 1).ok_or(format!("{flag} needs a value"))?;
                out.pairs.push((flag.to_owned(), value.clone()));
                i += 1;
            }
            other => return Err(format!("unexpected argument {other:?}")),
        }
        i += 1;
    }
    Ok(out)
}

impl Flags {
    fn get(&self, name: &str) -> Option<&str> {
        self.pairs
            .iter()
            .rev()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
}

fn questions(flags: &Flags) -> Result<(PathBuf, QuestionSet), String> {
    let path = flags
        .get("--questions")
        .map_or_else(|| workspace_root().join(DEFAULT_QUESTIONS), PathBuf::from);
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok((path, QuestionSet::from_json(&text)?))
}

fn write(path: &std::path::Path, text: &str) -> Result<(), String> {
    std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

fn run(flags: &Flags) -> Result<ExitCode, String> {
    let (_, set) = questions(flags)?;
    let timeout = flags
        .get("--timeout")
        .map(str::parse::<u64>)
        .transpose()
        .map_err(|e| format!("--timeout: {e}"))?
        .unwrap_or(600);
    let mut agent: Box<dyn Agent> = if flags.command.is_empty() {
        policy(flags.get("--agent").unwrap_or("baseline"))?
    } else {
        Box::new(External::spawn(
            &flags.command[0],
            &flags.command[1..],
            Duration::from_secs(timeout),
        )?)
    };
    let out = PathBuf::from(flags.get("--out").unwrap_or("."));
    let work = flags.get("--work").map_or_else(
        || std::env::temp_dir().join(format!("surface-bench-{}", std::process::id())),
        PathBuf::from,
    );
    let options = Options {
        backend: flags.get("--serve").map_or(Backend::InProcess, |bin| {
            Backend::Served(PathBuf::from(bin))
        }),
        work,
        keep_documents: flags.switches.iter().any(|s| s == "--transcripts"),
        only: flags
            .get("--only")
            .map(|ids| ids.split(',').map(str::to_owned).collect()),
    };
    let report = bench::evaluate(&set, agent.as_mut(), &options)?;
    drop(agent);
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    write(&out.join("surface-bench.json"), &bench::to_pretty(&report)?)?;
    let markdown = report.markdown();
    write(&out.join("surface-bench.md"), &markdown)?;
    print!("{markdown}");
    let t = report.totals;
    Ok(if t.passed == t.scored {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

fn pin(flags: &Flags) -> Result<ExitCode, String> {
    let (path, mut set) = questions(flags)?;
    let date = flags
        .get("--date")
        .ok_or("pin needs --date YYYY-MM-DD: the date is recorded beside the values")?;
    let options = Options {
        backend: Backend::InProcess,
        work: std::env::temp_dir().join(format!("surface-bench-pin-{}", std::process::id())),
        keep_documents: false,
        only: None,
    };
    let report = bench::evaluate(&set, &mut Baseline, &options)?;
    let pinned = bench::pin(&mut set, &report, &report.engine_version, date);
    set.validate()?;
    write(&path, &bench::to_pretty(&set)?)?;
    println!("pinned {} value(s): {}", pinned.len(), pinned.join(", "));
    Ok(ExitCode::SUCCESS)
}

fn schema(flags: &Flags) -> Result<ExitCode, String> {
    let out = flags.get("--out").map_or_else(
        || workspace_root().join("data/benchmarks/surface"),
        PathBuf::from,
    );
    for (name, schema) in bench::schemas() {
        write(&out.join(name), &bench::to_pretty(&schema)?)?;
    }
    Ok(ExitCode::SUCCESS)
}

fn agent(flags: &Flags) -> Result<ExitCode, String> {
    let mut agent = policy(flags.get("--policy").unwrap_or("baseline"))?;
    let stdin = std::io::stdin();
    let mut input = stdin.lock();
    let mut output = std::io::stdout().lock();
    serve_policy(agent.as_mut(), &mut input, &mut output).map_err(|e| e.to_string())?;
    Ok(ExitCode::SUCCESS)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(command) = args.first() else {
        eprintln!("usage: surface-bench run|agent|pin|schema [flags]");
        return ExitCode::from(2);
    };
    let outcome = flags(&args[1..]).and_then(|flags| match command.as_str() {
        "run" => run(&flags),
        "agent" => agent(&flags),
        "pin" => pin(&flags),
        "schema" => schema(&flags),
        other => Err(format!("unknown command {other:?}")),
    });
    match outcome {
        Ok(code) => code,
        Err(message) => {
            eprintln!("surface-bench: {message}");
            ExitCode::from(2)
        }
    }
}
