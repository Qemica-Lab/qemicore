//! Qemicore command line — and the Qemica engine entry point.
//!
//! The contract with the GUI is deliberately narrow:
//!
//! ```text
//! qemicore run --request req.json --output result.json
//! ```
//!
//! Request JSON in, `result.json` out at a given path — the calling convention
//! Qemica already uses for its Python sidecar, so Qemicore is selectable as a
//! `backend` with no new integration pathway in the app.
//!
//! Three further properties are contractual rather than incidental:
//!
//! - **Progress is newline-delimited JSON on stderr**, and explicitly ephemeral:
//!   the result file is the only source of truth, and nothing may be
//!   reconstructed from the stream. stdout stays clean so it can be piped.
//! - **Exit codes come from `QError::exit_code`**, so a pipeline branches on
//!   failure *class* without parsing anything.
//! - **A failed job still writes a result file.** A GUI must be able to show
//!   *why* a run failed, and an absent file forces it to guess.
//!
//! Argument parsing is hand-rolled: the surface is four flags, and a dependency
//! that must be license-audited is not worth it for that.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use qemicore::common::ctx::{Ctx, Progress, ProgressSink};
use qemicore::common::report::jsonl;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::CalcResult;
use qemicore::common::{QError, report};
use qemicore::workflow::container::sqlite::JobStatus;

mod cancel;
mod graph;
mod http;
mod quantum;
mod replay;
mod scheduler;
mod serve;

/// Emits progress as JSONL on stderr, for the Qemica progress channel.
///
/// The format itself lives in `qemicore_common::report::jsonl`, not here: it is
/// the engine contract, and while it lived in this binary it was the one
/// part of that contract the workspace test suite could not reach — and so the
/// only part with no test at all.
struct JsonlProgress {
    /// Render typed partial results and stage edges. Off by default, so the
    /// stream stays byte-identical to what a Qemica build predating partial
    /// results expects.
    detail: bool,
}

impl ProgressSink for JsonlProgress {
    fn emit(&self, progress: &Progress) {
        if let Some(line) = jsonl::line(progress, self.detail) {
            eprintln!("{line}");
        }
    }
}

/// The allocator of the static Linux binary.
///
/// musl's allocator takes one lock for every allocation, and the numerics
/// allocate from every thread of the pool: on 14 cores the static binary ran
/// 1.2 to 4.2 times slower than a glibc build of the same source. An
/// allocator changes where memory comes from and never an arithmetic result;
/// the energies and properties of the measured jobs are the same bits with
/// it. Other targets keep the system allocator.
#[cfg(all(target_os = "linux", target_env = "musl"))]
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// Take `--threads <N>` out of `args` and size the thread pool with it.
///
/// It is a flag of the process, not of a command: every command computes on
/// the one pool, and the pool is built before any of them parses its own
/// arguments.
fn take_threads(args: &mut Vec<String>) -> Result<(), QError> {
    let Some(at) = args.iter().position(|arg| arg == "--threads") else {
        return Ok(());
    };
    let count = args
        .get(at + 1)
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&count| count > 0)
        .ok_or_else(|| QError::InvalidInput {
            field: "argv".into(),
            message: format!(
                "--threads needs a positive integer; got {:?}",
                args.get(at + 1).map_or("nothing", String::as_str)
            ),
        })?;
    args.drain(at..=at + 1);
    qemicore::workflow::threads::limit(count)
}

/// Stack of the thread every command runs on: 64 MiB, as a served job's
/// (`serve::JOB_STACK_BYTES`). The process's own main thread has what the
/// platform gives it — 8 MiB on Linux and macOS, 1 MiB on Windows, where
/// `capsule refresh` overflowed it in the first release build —
/// and `RUST_MIN_STACK` does not reach it.
const MAIN_STACK_BYTES: usize = 64 << 20;

fn main() -> std::process::ExitCode {
    std::thread::Builder::new()
        .name("main".into())
        .stack_size(MAIN_STACK_BYTES)
        .spawn(dispatch)
        .expect("qemicore: cannot start the command thread")
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

fn dispatch() -> std::process::ExitCode {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(error) = take_threads(&mut args) {
        return exit_for(&error);
    }
    match args.first().map(String::as_str) {
        Some("run") => cmd_run(&args[1..]),
        Some("model-run") => cmd_model_run(&args[1..]),
        Some("circuit") => quantum::cmd_circuit(&args[1..]),
        Some("simulate") => quantum::cmd_simulate(&args[1..]),
        Some("convert") => quantum::cmd_convert(&args[1..]),
        Some("prepare") => quantum::cmd_prepare(&args[1..]),
        Some("estimate") => quantum::cmd_estimate(&args[1..]),
        Some("solve") => quantum::cmd_solve(&args[1..]),
        Some("cost") => quantum::cmd_cost(&args[1..]),
        Some("embed") => quantum::cmd_embed(&args[1..]),
        Some("import-results") => quantum::cmd_import_results(&args[1..]),
        Some("measurement-programs") => quantum::cmd_measurement_programs(&args[1..]),
        Some("campaign") => cmd_campaign(&args[1..]),
        Some("train") => cmd_train(&args[1..]),
        Some("graph") => graph::cmd_graph(&args[1..]),
        Some("codes") => cmd_codes(&args[1..]),
        Some("capabilities") => cmd_capabilities(&args[1..]),
        Some("manual") => cmd_manual(&args[1..]),
        Some("plan") => cmd_plan(&args[1..]),
        Some("query") => cmd_query(&args[1..]),
        Some("explain") => cmd_explain(&args[1..]),
        Some("record") => replay::cmd_record(&args[1..]),
        Some("replay") => replay::cmd_replay(&args[1..]),
        Some("capsule") => replay::cmd_capsule(&args[1..]),
        Some("sbom") => replay::cmd_sbom(&args[1..]),
        Some("answer-species") => cmd_answer_species(&args[1..]),
        Some("trajectory") => cmd_trajectory(&args[1..]),
        Some("serve") => serve::cmd_serve(&args[1..]),
        Some("worker") => cmd_worker(&args[1..]),
        Some("submit") => scheduler::cmd_submit(&args[1..]),
        Some("jobs") => scheduler::cmd_jobs(&args[1..]),
        Some("about" | "--version" | "-V") => cmd_about(),
        Some("help" | "--help" | "-h") | None => {
            print_usage();
            std::process::ExitCode::SUCCESS
        }
        Some(other) => {
            eprintln!("qemicore: unknown command {other:?}\n");
            print_usage();
            exit_for(&QError::InvalidInput {
                field: "argv".into(),
                message: format!("unknown command {other:?}"),
            })
        }
    }
}

/// The two later file exports of `run`, for `qemicore help`.
const RUN_EXPORTS: &str = "                 [--fchk <file>]         write the orbitals of an HF or
                                         Kohn-Sham single point as a
                                         formatted checkpoint file
                 [--operators <file>]    with --fcidump: write property
                                         operators over the same active
                                         orbitals (task.operators; dipole,
                                         charges and spin populations when
                                         the request names no families),
                                         for `estimate --properties`. The
                                         file records the hash of that
                                         FCIDUMP, so it is refused without
                                         --fcidump. Both flags set their
                                         task member, as --molden does
";

fn print_usage() {
    println!("{}", usage_text());
}

/// The CLI's commands as data, parsed from [`usage_text`], for the structured
/// manual.
pub(crate) fn manual_commands() -> serde_json::Value {
    qemicore::workflow::manual::commands_from_usage(&usage_text())
}

/// The usage text `qemicore help` prints: the one source of the commands and
/// their flags, which the structured manual parses rather than restates.
// One text literal; splitting it would only scatter the usage across helpers.
#[allow(clippy::too_many_lines)]
fn usage_text() -> String {
    format!(
        "\
qemicore {version}

USAGE
  qemicore model-run --request <model.json> --output <result.json>
                 [--memory-gib <N>] [--cancel-file <path>] [--stream <mode>]
                 [--model-store <models.sqlite>]
                            bounded, unvalidated native ECP model gradient or
                            optimization; all qbas/qecp data embedded in JSON;
                            optional separate local model cache; no physical
                            ECP claim or network access
  qemicore run --request <in.toml|in.json> --output <out.json> [--report <out.md>]
                 [--stability <mode>]    off | check | follow (default check)
                 [--grid <preset>]       coarse | medium | fine, for DFT only
                 [--memory-gib <N>]      ceiling for the calculation (default 4)
                 [--cancel-file <path>]  cancel when this path appears
                 [--stream <mode>]       summary (default) | partial
                 [--store <file.qdb>]    reuse and record results by content hash
                 [--verify-cache]        natively audit every reusable cache key
                 [--verify-cache-every <N>] audit approximately 1/N distinct keys
                 [--cube-dir <dir>]      where task.cubes writes its .cube files
                 [--molden <file>]       write the orbitals as a molden file
{RUN_EXPORTS}                 [--fcidump <file>]      write the active-space Hamiltonian
                                         of a CASSCF, NEVPT2, CASPT2 or SCI
                                         job, or of a resource estimate with
                                         task.active_space, as an FCIDUMP
                 [--model <file>]        write the downfolded model of a
                                         [cell] job (task.prop = downfold)
                                         as JSON
                 [--hr-dat <file>]       write its H(R) in the Wannier90
                                         _hr.dat layout, in eV
                 [--cosmo <file>]        write the conductor-limit surface
                                         of a C-PCM or COSMO job as a
                                         TURBOMOLE-layout .cosmo file
                 [--provider <site=name>] who decides an adaptive step:
                                         initial_guess = learned:v3 or
                                         planner = learned:v1 (or default);
                                         written into task.providers, so
                                         hashed; repeatable. The decisions
                                         are in the result's `decisions`
                 [--weights [<site>=]<file>] a provider retrained by
                                         `qemicore train`, named
                                         learned:<version>; repeatable; its
                                         hash enters the cache key
                 [--workers <h:p,h:p>]   replace engine.workers (not hashed;
                                         what `qemicore submit` scripts pass)

Both --stability and --grid are written into the request before it is
hashed, so they are part of the run id. --memory-gib is not: it constrains
running the calculation without describing it, and is recorded under `run`.
--cube-dir is not either, and for the opposite reason: which fields to
render is in the request and is hashed, but where the files land is a
property of this invocation. A request asking for cubes without it is
refused rather than written somewhere chosen for you. --fcidump, like
--molden, is the request and the destination at once: it sets task.fcidump,
which is hashed, and names the file, which is not. The file is what
`qemicore circuit`, `prepare`, `estimate` and `solve` take as --hamiltonian.
--model and --hr-dat do the same for cell.downfold.export (json, hr_dat),
and --cosmo for method.continuum.conductor.export_cosmo.
  qemicore campaign --db <campaign.qdb> [--stream <mode>] [--memory-gib <N>]
                            run every pending job in a SQLite campaign
                            container, writing each result back into it
  qemicore codes [--json | --check <path>]
                            list stable error codes and exit codes;
                            --json is the versioned artifact
  qemicore train --store <file.qdb> [--provider guess|overlap|planner|all]
                 [--version <v>] [--out <weights.json | dir>] [--benchmark]
                            the local-first flywheel: read the finished runs and
                            quantum documents of a store or campaign file
                            (deduplicated by id) and retrain each provider named
                            on the committed data plus the store's: the
                            pair-density guess (densities recomputed from the
                            stored geometries), the overlap estimate (stored exact overlaps
                            of prepare documents) and the planner (hydrogenation
                            residuals formed across stored rungs). Default
                            versions v3-local (guess) and v1-local (the others);
                            each card names the store's hash. A provider the
                            store gave nothing new is skipped by name. With
                            several providers --out is a directory of
                            <site>.json files. --benchmark also runs the guess's
                            held-out comparison (minutes) and writes the classes
                            it admits into the file; without it the file keeps
                            the committed model's. Use a file with run, plan
                            or serve --weights <site>=<file> and --provider
                            <site>=learned:<version>
  qemicore plan --request <in.toml|in.json> [--memory-gib <N>] [--provider <site=name>]
                 [--weights [<site>=]<file>]
                            what the request would run, without running it:
                            the run id, the canonical spec, the level and its
                            rationale, the basis size, and whether the
                            two-electron representation fits the ceiling
  qemicore worker [--listen <host:port>] [--memory-gib <N>] [--cancel-file <path>]
                            serve the Fock-build tiles of a job naming this
                            address in engine.workers, until cancelled;
                            prints `listening on ADDR` (default
                            127.0.0.1:0, a free port). The session token is
                            read from QEMICORE_DIST_TOKEN, as the
                            coordinator's is. --memory-gib is the ceiling of
                            its budgeted allocations (none without it)
  qemicore serve [--max-seconds <S>] [--max-session-seconds <S>] [--max-jobs <N>]
                 [--max-jobs-per-minute <N>] [--max-requests-per-minute <N>]
                 [--max-concurrent-calls <N>] [--memory-gib <N>] [--call-memory-gib <N>]
                 [--max-call-disk-mib <N>] [--max-disk-mib <N>] [--limits <file.json>]
                 [--store <file.qdb>] [--http <127.0.0.1:PORT> [--allow-remote]]
                 [--weights [<site>=]<file>]
                            the same operations over the Model Context
                            Protocol on stdin/stdout, one JSON-RPC message per
                            line, for agent frameworks: tools capabilities,
                            codes, manual, session, plan, run, graph, quantum,
                            explain, query. With --http, over HTTP instead
                            (POST /mcp, one JSON-RPC message per request, a
                            session per client sharing the store), loopback
                            only unless --allow-remote, every request carrying
                            Authorization: Bearer <QEMICORE_SERVE_TOKEN, or
                            the token printed at start>.
                            Every guardrail has a finite default, listed under
                            `guardrails` in capabilities; session and rate
                            ceilings take `unlimited` to lift them explicitly.
                            A run the plan prices above the wall-time ceiling
                            (default 3600 s) is refused; one past it is
                            cancelled with a CANCELLED result
  qemicore explain --db <file.qdb> --run <id> [--json]
                            a finished calculation from a store or campaign
                            by its run id: its report, or with --json what was
                            asked, what ran, why, what was refused or warned,
                            the uncertainty report, the row and the document
  qemicore explain --code <CODE>
                            an error, warning or guardrail code: meaning,
                            conditions, exit code and way through, as JSON
  qemicore explain --result <result.json>
                            the same explanation of a result file, as JSON
  qemicore manual [--json | --check <path>]
                            the structured manual as JSON: commands, tools,
                            job fields, properties, methods and codes;
                            --check byte-compares a committed copy
  qemicore answer-species --db <file.qdb> --run <id> --label <name> [--role <r>] [--coefficient <n>]
                            a species record for a rate/equilibrium/pka/redox job's `answer` block
  qemicore trajectory --request <job.json> --result <result.json> [--extxyz <file>] [--continue <job.json>] [--steps <n>]
                            the frames of an MD result as extended XYZ, and the job that continues it
  qemicore query --db <file.qdb> [--max-error <E>] [--level <L>] [--method <M>]
                 [--basis <B>] [--formula <F>] [--experiment <K>]
                 [--status <ok|warn|fail>] [--dominant <kind>]
                 [--confidence <bound|calibrated|heuristic>] [--limit <N>]
                 [--origin <campaign|store>] [--after <sequence>]
                 [--has-block <name>] [--json]
                            finished results out of a campaign or store file,
                            filtered on the queryable columns — the
                            error budget among them, so 'every result below
                            1 kcal/mol' is a flag rather than a parsing script.
                            --max-error takes the same units as task.target and
                            compares against the worse side of the interval
{quantum}  qemicore capabilities [--json]
                            what this build computes, as data:
                            methods with parameters and budget terms, properties,
                            basis sets, Fock builds, error codes — assembled from
                            the method cards and the engine's own tables
  qemicore about            version and build information

The `run` form is the engine contract: request JSON in,
result.json out. Progress is JSONL on stderr and is ephemeral; the result
file is the only source of truth. --stream partial adds typed partial
results (SCF residuals, gradient components, ladder rungs, optimization
cycles) and stage
enter/leave edges to that stream; --stream summary is the default and is
byte-identical to the stream before those existed.

{quantum_notes}--threads <N>, on any command, is the number of threads it computes on.
Without it that is RAYON_NUM_THREADS, or else every CPU the process may use
(the cores a batch scheduler confines it to). The count never changes a
result.

SIGINT or SIGTERM cancels gracefully and still writes a result (exit 130);
a second one exits at once. --cancel-file is the portable equivalent, and
the only route on Windows, where termination cannot be caught.",
        version = env!("CARGO_PKG_VERSION"),
        quantum = format_args!(
            "{}{}{}{}",
            quantum::USAGE,
            replay::USAGE,
            graph::USAGE,
            scheduler::USAGE
        ),
        quantum_notes = quantum::USAGE_NOTES,
    )
}

fn cmd_about() -> std::process::ExitCode {
    println!("qemicore {}", env!("CARGO_PKG_VERSION"));
    println!("engine: native-md (McMurchie-Davidson, general angular momentum)");
    println!("determinism: strong/fp64");
    println!("license: Apache-2.0");
    replay::about();
    std::process::ExitCode::SUCCESS
}

/// Run every pending job in a SQLite campaign container.
///
/// The container is the queue *and* the result store, which is the point: a
/// 10⁴-job campaign in a directory of JSON sidecars is the same design with more
/// inodes and no way to ask "which of these failed".
///
/// Jobs run **serially and in insertion order**, which is a deliberate choice
/// rather than a missing feature. Parallelism across molecules is permitted,
/// but a parallel runner needs the claim to be genuinely atomic across
/// processes, a retry policy for a worker that dies holding a claim, and a
/// story for a shared memory budget. None of those exist yet, and a runner that
/// looked parallel without them would lose jobs. Order is also what makes a
/// campaign reproducible.
///
/// A failing job does not stop the campaign. Its structured error is written
/// into its own result row and the run continues, because the alternative — one
/// bad geometry in position 300 ending a 10⁴-job sweep — is the behaviour that
/// makes people write their own runner.
fn cmd_campaign(args: &[String]) -> std::process::ExitCode {
    let parsed = match parse_campaign_args(args) {
        Ok(parsed) => parsed,
        Err(error) => return exit_for(&error),
    };
    let (db, memory_gib, stream_detail) = parsed;

    let ctx = Ctx::new()
        .with_progress(Arc::new(JsonlProgress {
            detail: stream_detail,
        }))
        .with_memory_limit(memory_gib.saturating_mul(1 << 30));

    let mut campaign = match qemicore::workflow::container::sqlite::Campaign::open(&db) {
        Ok(campaign) => campaign,
        Err(error) => return exit_for(&error),
    };
    // Queue and memoization share the embedded database. Keep every submitted
    // row, but reuse a compatible calculation through the same guards as run.
    let mut store = match qemicore::workflow::store::SqliteStore::open(&db) {
        Ok(store) => store,
        Err(error) => return exit_for(&error),
    };

    let pending = match campaign.with_status(JobStatus::Pending) {
        Ok(jobs) => jobs,
        Err(error) => return exit_for(&error),
    };
    let total = pending.len();
    eprintln!("qemicore: {total} pending job(s) in {}", db.display());

    let mut completed = 0_usize;
    let mut failed = 0_usize;
    for (index, job) in pending.iter().enumerate() {
        if ctx.check_cancelled().is_err() {
            eprintln!("qemicore: cancelled after {index} of {total}");
            break;
        }
        match campaign.try_claim(job.id) {
            Ok(true) => {}
            Ok(false) => continue,
            Err(error) => return exit_for(&error),
        }
        let scoped = ctx.child(&format!("job{}", job.id));
        // A failure is recorded, not propagated: `CalcResult::failed` is the
        // same document a single `run` writes, so a campaign row and a sidecar
        // carry identical information about what went wrong. A panic is
        // recorded the same way, behind the unwind barrier `run` uses: without
        // it one bug would end the sweep and leave this row `running` forever.
        let result = match guard("cli/campaign", || {
            qemicore::workflow::store::execute_cached(&scoped, &job.spec, Some(&mut store))
        }) {
            Ok(result) => result,
            Err(error) => {
                let remediation = qemicore::workflow::remediation::for_error(&error, &job.spec);
                let mut failed = qemicore::common::schema::result::CalcResult::failed(
                    qemicore::workflow::run_info(&scoped, "unknown", 0.0),
                    String::new(),
                    error,
                );
                failed.remediation = remediation;
                failed
            }
        };
        // Counted from the result's own status, not from whether `execute`
        // returned `Err`. Most refusals come back as `Ok` carrying a failed
        // result — that is the whole point of the structured taxonomy — so
        // counting the `Err` arm reported "3 done, 0 failed" for a sweep with a
        // dead job in it, which is the one number a campaign summary exists to
        // get right.
        if result.status == qemicore::common::schema::result::Status::Fail {
            failed += 1;
        }
        if let Err(error) = campaign.finish(job.id, &result) {
            return exit_for(&error);
        }
        completed += 1;
    }

    eprintln!("qemicore: {} done, {failed} failed", completed - failed);
    if failed > 0 {
        // Distinguishable from a clean sweep without parsing stderr, and from a
        // container-level failure, which exits by its own error class above.
        return std::process::ExitCode::from(1);
    }
    std::process::ExitCode::SUCCESS
}

/// Parse `campaign` arguments: `--db` is required.
fn parse_campaign_args(args: &[String]) -> Result<(PathBuf, u64, bool), QError> {
    let mut db: Option<PathBuf> = None;
    let mut memory_gib = DEFAULT_MEMORY_GIB;
    let mut stream_detail = false;
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--db" | "-d" => db = Some(PathBuf::from(flag_value(args, &mut i, flag)?)),
            "--stream" => {
                stream_detail = match flag_value(args, &mut i, flag)? {
                    "summary" => false,
                    "partial" => true,
                    other => {
                        return Err(QError::InvalidInput {
                            field: "argv".into(),
                            message: format!("--stream takes summary or partial; got {other:?}"),
                        });
                    }
                };
            }
            "--memory-gib" => {
                let value = flag_value(args, &mut i, flag)?;
                memory_gib = match value.parse::<u64>() {
                    Ok(v) if v > 0 => v,
                    _ => {
                        return Err(QError::InvalidInput {
                            field: "argv".into(),
                            message: format!(
                                "--memory-gib needs a positive integer; got {value:?}"
                            ),
                        });
                    }
                };
            }
            other => {
                return Err(QError::InvalidInput {
                    field: "argv".into(),
                    message: format!("unexpected argument {other:?}"),
                });
            }
        }
        i += 1;
    }
    let Some(db) = db else {
        return Err(QError::InvalidInput {
            field: "argv".into(),
            message: "campaign needs --db <campaign.qdb>".into(),
        });
    };
    Ok((db, memory_gib, stream_detail))
}

/// The published error-code list, so Qemica's
/// remediation policy can map codes without pattern-matching messages.
///
/// Three forms, one source. The table is for a human; `--json` is the versioned
/// release artifact; `--check` re-renders and byte-compares against a committed
/// copy, which is how the artifact stays honest between releases. That is
/// `manual-gen`'s discipline applied to a second generated file, with the
/// difference that here the *shipped binary* produces the artifact describing
/// itself.
/// `qemicore plan`: the run's identity, level and memory need, without the
/// run. JSON always, for the same reason as `capabilities`.
#[allow(clippy::too_many_lines)] // One arm per flag, then the plan and its report.
fn cmd_plan(args: &[String]) -> std::process::ExitCode {
    // A graph is priced by the graph's own planner, step by step.
    if args.iter().any(|arg| arg == "--graph") {
        return graph::cmd_plan(args);
    }
    let mut request: Option<PathBuf> = None;
    let mut memory_gib = DEFAULT_MEMORY_GIB;
    let mut providers: Vec<(String, String)> = Vec::new();
    let mut weights: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => {
                weights.push(match flag_value(args, &mut i, "--weights") {
                    Ok(value) => value.to_owned(),
                    Err(error) => return exit_for(&error),
                });
            }
            "--request" | "-r" => {
                request = Some(PathBuf::from(match flag_value(args, &mut i, "--request") {
                    Ok(value) => value,
                    Err(error) => return exit_for(&error),
                }));
            }
            "--provider" => match flag_value(args, &mut i, "--provider").and_then(provider_flag) {
                Ok(pair) => providers.push(pair),
                Err(error) => return exit_for(&error),
            },
            "--memory-gib" => {
                let value = match flag_value(args, &mut i, "--memory-gib") {
                    Ok(value) => value,
                    Err(error) => return exit_for(&error),
                };
                memory_gib = match value.parse::<u64>() {
                    Ok(n) if n >= 1 => n,
                    _ => {
                        return exit_for(&QError::InvalidInput {
                            field: "argv".into(),
                            message: format!(
                                "--memory-gib wants a positive integer, got {value:?}"
                            ),
                        });
                    }
                };
            }
            other => {
                return exit_for(&QError::InvalidInput {
                    field: "argv".into(),
                    message: format!("unexpected argument {other:?} to `plan`"),
                });
            }
        }
        i += 1;
    }
    let Some(request) = request else {
        return exit_for(&QError::InvalidInput {
            field: "argv".into(),
            message: "`plan` needs --request <file>".into(),
        });
    };
    let text = match std::fs::read_to_string(&request) {
        Ok(text) => text,
        Err(e) => return exit_for(&QError::io(request.display().to_string(), &e)),
    };
    let mut spec = match JobSpec::from_container(&request, &text) {
        Ok(spec) => spec,
        Err(error) => return exit_for(&error),
    };
    if let Err(error) = name_providers(&mut spec, &providers) {
        return exit_for(&error);
    }
    // A planner the job names is consulted, and the plan is of what it
    // decided; the decision is printed beside it.
    let memory = memory_gib.saturating_mul(1 << 30);
    let (spec, decision) = match planned(&spec, memory, &weights) {
        Ok(decided) => decided,
        Err(error) => return exit_for(&error),
    };
    let plan = match qemicore::workflow::plan(&spec, memory) {
        Ok(document) => document,
        Err(error) => return exit_for(&error),
    };
    // The same `uncertainty_report` the served `plan` carries: the dominant
    // term and the out-of-distribution verdict, before running.
    let mut document = match serde_json::to_value(&plan) {
        Ok(value) => value,
        Err(error) => {
            eprintln!("qemicore: cannot render the plan: {error}");
            return std::process::ExitCode::FAILURE;
        }
    };
    if let Some(object) = document.as_object_mut()
        && let Ok(report) =
            serde_json::to_value(qemicore::workflow::explain::uncertainty::for_plan(&plan))
    {
        object.insert("uncertainty_report".into(), report);
    }
    if let (Some(object), Some(decision)) = (document.as_object_mut(), decision)
        && let Ok(decision) = serde_json::to_value(&decision)
    {
        object.insert("decisions".into(), serde_json::json!([decision]));
    }
    match serde_json::to_string_pretty(&document) {
        Ok(text) => {
            println!("{text}");
            std::process::ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("qemicore: cannot render the plan: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}

/// One `--provider site=name` flag: a decision site of `task.providers` and
/// the provider's name.
fn provider_flag(value: &str) -> Result<(String, String), QError> {
    let sites = qemicore::common::schema::providers::SITES;
    match value.split_once('=') {
        Some((site, name)) if sites.contains(&site) && !name.is_empty() => {
            Ok((site.to_owned(), name.to_owned()))
        }
        _ => Err(QError::InvalidInput {
            field: "--provider".into(),
            message: format!(
                "expected <site>=<name> with a site of {}; got {value:?}",
                sites.join(", ")
            ),
        }),
    }
}

/// Write `--provider` flags into the job: the flag is the request, as
/// `--stability` is, and so it is hashed.
fn name_providers(spec: &mut JobSpec, providers: &[(String, String)]) -> Result<(), QError> {
    for (site, name) in providers {
        let names = spec.task.providers.get_or_insert_with(Default::default);
        *names.slot(site).ok_or_else(|| QError::InvalidInput {
            field: "--provider".into(),
            message: format!("no decision site {site:?}"),
        })? = Some(name.clone());
    }
    Ok(())
}

/// `qemicore train`: the flywheel over a store, the scan printed.
fn cmd_train(args: &[String]) -> std::process::ExitCode {
    match train(args) {
        Ok(document) => match serde_json::to_string_pretty(&document) {
            Ok(text) => {
                println!("{text}");
                std::process::ExitCode::SUCCESS
            }
            Err(error) => {
                eprintln!("qemicore: cannot render the scan: {error}");
                std::process::ExitCode::FAILURE
            }
        },
        Err(error) => exit_for(&error),
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "one arm per flag, then each provider's file and its line of the report"
)]
fn train(args: &[String]) -> Result<serde_json::Value, QError> {
    use qemicore::ai::{flywheel, pair_density};
    let mut store: Option<PathBuf> = None;
    let mut providers = vec![flywheel::Provider::Guess];
    let mut version: Option<String> = None;
    let mut out: Option<PathBuf> = None;
    let mut benchmark = false;
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].clone();
        match flag.as_str() {
            "--store" | "--db" => store = Some(PathBuf::from(flag_value(args, &mut i, &flag)?)),
            "--provider" => {
                providers = flywheel::Provider::parse_many(flag_value(args, &mut i, &flag)?)?;
            }
            "--version" => version = Some(flag_value(args, &mut i, &flag)?.to_owned()),
            "--out" => out = Some(PathBuf::from(flag_value(args, &mut i, &flag)?)),
            "--benchmark" => benchmark = true,
            other => {
                return Err(QError::InvalidInput {
                    field: "argv".into(),
                    message: format!("unexpected argument {other:?} to `train`"),
                });
            }
        }
        i += 1;
    }
    let store = store.ok_or_else(|| QError::InvalidInput {
        field: "argv".into(),
        message: "`train` needs --store <file.qdb>: the store or campaign to read".into(),
    })?;
    if benchmark && !providers.contains(&flywheel::Provider::Guess) {
        return Err(QError::InvalidInput {
            field: "argv".into(),
            message: "--benchmark reruns the guess's held-out comparison; the other providers \
                      have none to rerun"
                .into(),
        });
    }
    let single = providers.len() == 1;
    let ctx = Ctx::new();
    let training = flywheel::train(&ctx, &store, &providers, version.as_deref())?;
    if single && let Some((provider, reason)) = training.skipped.first() {
        return Err(QError::InvalidInput {
            field: "flywheel".into(),
            message: format!("{} not retrained: {reason}", provider.site()),
        });
    }
    // One provider: --out is its file. Several: --out is a directory, one
    // `<site>.json` in it per provider retrained.
    if !single && let Some(dir) = &out {
        std::fs::create_dir_all(dir).map_err(|e| QError::io(dir.display().to_string(), &e))?;
    }
    let mut lines = Vec::new();
    let mut summaries = None;
    for trained in &training.trained {
        let mut text = trained.text.clone();
        let mut weights_hash = trained.weights_hash.clone();
        if benchmark && trained.provider == flywheel::Provider::Guess {
            let (mut model, _): (pair_density::PairDensityModel, String) =
                qemicore::ai::model::open(&text, pair_density::SCHEMA)?;
            pair_density::measure(&ctx, &mut model)?;
            text = qemicore::ai::model::seal(&model, pair_density::SCHEMA)?;
            weights_hash = qemicore::ai::model::weights_hash(&model, pair_density::SCHEMA)?;
            summaries = Some(benchmark_summary(&model));
        }
        let path = out.as_ref().map(|o| {
            if single {
                o.clone()
            } else {
                o.join(format!("{}.json", trained.provider.site()))
            }
        });
        if let Some(path) = &path {
            write_atomic(path, text.as_bytes())?;
        }
        let site = trained.provider.site();
        let name = trained.name();
        lines.push(serde_json::json!({
            "provider": site,
            "version": trained.version,
            "name": name,
            "weights_hash": weights_hash,
            "examples": trained.examples,
            "used": trained.used,
            "out": path.as_ref().map_or(serde_json::Value::Null, |p| p.display().to_string().into()),
            "use": format!(
                "qemicore run --request <job> --weights {site}=<this file> --provider {site}={name}"
            ),
        }));
    }
    let mut document = scan_document(&store, &training.scan)?;
    document["trained"] = lines.clone().into();
    document["not_retrained"] = training
        .skipped
        .iter()
        .map(|(p, reason)| serde_json::json!({"provider": p.site(), "reason": reason}))
        .collect::<Vec<_>>()
        .into();
    if single && let Some(line) = lines.first() {
        // The one provider's line at the top level, as before `all` existed.
        for key in ["provider", "version", "name", "weights_hash", "out", "use"] {
            document[key] = line[key].clone();
        }
        document["retrained"] = true.into();
    }
    if let Some(summaries) = summaries {
        document["benchmark"] = summaries;
    }
    Ok(document)
}

/// What `train` read from a store, as JSON.
fn scan_document(
    store: &Path,
    scan: &qemicore::ai::flywheel::Scan,
) -> Result<serde_json::Value, QError> {
    let internal = |e: serde_json::Error| QError::Internal {
        location: "train".into(),
        message: e.to_string(),
    };
    Ok(serde_json::json!({
        "store": store.display().to_string(),
        "store_hash": scan.store_hash,
        "runs": scan.runs,
        "duplicates": scan.duplicates,
        "documents": scan.documents,
        "records": scan.records.len(),
        "skipped": serde_json::to_value(&scan.skipped).map_err(internal)?,
        "providers": serde_json::to_value(&scan.providers).map_err(internal)?,
    }))
}

/// What the held-out comparison of a retrained guess decided, per basis and
/// class of molecule: the cases, the mean Fock builds from SAD and from the
/// guess, how many cases took fewer, as many or more than SAD or failed,
/// and whether the class is admitted (never more, none failed, fewer on
/// average) — the envelope the benchmarked file carries.
fn benchmark_summary(model: &qemicore::ai::pair_density::PairDensityModel) -> serde_json::Value {
    let mut summaries = serde_json::Map::new();
    for basis in &model.bases {
        let classes: Vec<serde_json::Value> = basis
            .admissions
            .iter()
            .map(|a| {
                serde_json::json!({
                    "class": a.class,
                    "admitted": a.admitted,
                    "cases": a.cases,
                    "fewer": a.fewer,
                    "equal": a.equal,
                    "more": a.more,
                    "failed": a.failed,
                    "sad_iterations": a.sad,
                    "learned_iterations": a.learned,
                })
            })
            .collect();
        summaries.insert(basis.basis.clone(), classes.into());
    }
    serde_json::Value::Object(summaries)
}

/// The registry of `--weights [site=]<file>` (repeatable): the build's
/// providers and each retrained provider a file holds, under
/// `learned:<its version>` at its site — the one named before `=`, or the
/// one the file's schema names.
pub(crate) fn local_registry(
    ctx: &Ctx,
    weights: &[String],
) -> Result<qemicore::providers::Local, QError> {
    let mut local = qemicore::providers::Local::new();
    for value in weights {
        let (site, path) = match value.split_once('=') {
            Some((site, path)) if qemicore::common::schema::providers::SITES.contains(&site) => {
                (Some(site), path)
            }
            _ => (None, value.as_str()),
        };
        let text = std::fs::read_to_string(path).map_err(|e| QError::io(path.to_owned(), &e))?;
        local = match site {
            Some(site) => local.with_site(ctx, site, &text)?,
            None => local.with_weights(ctx, &text)?,
        };
    }
    Ok(local)
}

/// The providers `spec` names, through the build's registry or, with
/// `--weights`, through the local one.
fn resolve_providers(
    ctx: &Ctx,
    spec: &JobSpec,
    weights: &[String],
) -> Result<qemicore::workflow::Providers, QError> {
    if weights.is_empty() {
        return qemicore::providers::resolve(ctx, spec);
    }
    qemicore::providers::resolve_with(ctx, spec, &local_registry(ctx, weights)?)
}

/// Every `--weights` value taken out of `args`, for the commands that read
/// the rest themselves.
pub(crate) fn take_weights(args: &[String]) -> Result<(Vec<String>, Vec<String>), QError> {
    let mut rest = Vec::with_capacity(args.len());
    let mut weights = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--weights" {
            weights.push(flag_value(args, &mut i, "--weights")?.to_owned());
        } else {
            rest.push(args[i].clone());
        }
        i += 1;
    }
    Ok((rest, weights))
}

/// The job a planner named in it decides, and the decision; the job itself
/// when it names none.
fn planned(
    spec: &JobSpec,
    memory: u64,
    weights: &[String],
) -> Result<
    (
        JobSpec,
        Option<qemicore::common::provenance::record::DecisionRecord>,
    ),
    QError,
> {
    let ctx = Ctx::new().with_memory_limit(memory);
    let providers = resolve_providers(&ctx, spec, weights)?;
    if providers.planner.is_none() {
        return Ok((spec.clone(), None));
    }
    qemicore::workflow::providers::decide(&ctx, spec, &providers)
}

/// The capabilities document, JSON always: it exists for callers that consume
/// no prose, and a human can read JSON. `--json` is accepted so the spelling
/// the plan uses works.
fn cmd_capabilities(args: &[String]) -> std::process::ExitCode {
    match args.first().map(String::as_str) {
        None | Some("--json") => {}
        Some(other) => {
            return exit_for(&QError::InvalidInput {
                field: "argv".into(),
                message: format!("unexpected argument {other:?} to `capabilities`"),
            });
        }
    }
    let document = match qemicore::workflow::capabilities_document() {
        Ok(document) => document,
        Err(error) => return exit_for(&error),
    };
    match serde_json::to_string_pretty(&document) {
        Ok(text) => {
            println!("{text}");
            std::process::ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("qemicore: cannot render the capabilities document: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}

fn cmd_codes(args: &[String]) -> std::process::ExitCode {
    let document = qemicore::workflow::code_catalogue_document();
    let rendered = match serde_json::to_string_pretty(&document) {
        Ok(text) => format!("{text}\n"),
        Err(error) => {
            eprintln!("qemicore: cannot render the code catalogue: {error}");
            return std::process::ExitCode::FAILURE;
        }
    };

    match args.first().map(String::as_str) {
        None => {
            println!("{:<22} {:>4}  MEANING", "CODE", "EXIT");
            for entry in &document.codes {
                println!(
                    "{:<22} {:>4}  {}",
                    entry.code, entry.exit_code, entry.meaning
                );
            }
        }
        Some("--json") => print!("{rendered}"),
        Some("--check") => {
            let Some(path) = args.get(1) else {
                return exit_for(&QError::InvalidInput {
                    field: "argv".into(),
                    message: "codes --check needs a path".into(),
                });
            };
            let committed = std::fs::read_to_string(path).unwrap_or_default();
            // Line endings normalized, so the Windows CI leg cannot fail on a
            // checkout setting rather than on a real difference — the trap
            // `card-check` documents having already hit once.
            if committed.replace("\r\n", "\n") == rendered {
                println!("qemicore: {path} is up to date");
                return std::process::ExitCode::SUCCESS;
            }
            eprintln!(
                "qemicore: {path} is stale. An error code changed and the published \
                 artifact was not regenerated.\n  Run `qemicore codes --json > {path}` \
                 and commit the result."
            );
            return std::process::ExitCode::from(2);
        }
        Some(other) => {
            return exit_for(&QError::InvalidInput {
                field: "argv".into(),
                message: format!("codes takes --json or --check <path>; got {other:?}"),
            });
        }
    }
    std::process::ExitCode::SUCCESS
}

/// Default memory ceiling, in GiB.
///
/// Chosen so the dense-ERI path refuses politely rather than being killed by the
/// allocator: the array is `nbf^4 * 8` bytes, so 4 GiB corresponds to roughly
/// 150 basis functions. That is the *hard* ceiling — above it the allocation is
/// refused with `MEMORY_EXCEEDED`.
///
/// It is not the same figure as the ~100 functions (800 MB) quoted in the
/// integral engine, and the two are not in conflict: 150 is where the memory runs
/// out, 100 is where the `O(n^4)` build time stops being pleasant. A 140-function
/// job fits in the budget and will still be slow. Both are short of where the
/// stored-integral approach stops being the right algorithm at all.
/// Raise the ceiling with `--memory-gib`.
const DEFAULT_MEMORY_GIB: u64 = 4;

/// Everything `qemicore run` accepts on the command line.
#[derive(Debug)]
struct RunArgs {
    request: PathBuf,
    output: PathBuf,
    report_path: Option<PathBuf>,
    cancel_file: Option<PathBuf>,
    memory_gib: u64,
    stability: Option<String>,
    grid: Option<String>,
    stream_detail: bool,
    store: Option<PathBuf>,
    verification: Option<qemicore::workflow::store::Verification>,
    cube_dir: Option<PathBuf>,
    molden: Option<PathBuf>,
    fchk: Option<PathBuf>,
    fcidump: Option<PathBuf>,
    operators: Option<PathBuf>,
    model: Option<PathBuf>,
    hr_dat: Option<PathBuf>,
    cosmo: Option<PathBuf>,
    overrides: RunOverrides,
}

/// What the command line writes into the job beyond the file flags: the
/// stability mode and grid (hashed), the providers (`--provider`, hashed)
/// and the worker list (`--workers`, not hashed: who computes a Fock build
/// never changes its bits).
#[derive(Debug, Clone, Default)]
struct RunOverrides {
    stability: Option<String>,
    grid: Option<String>,
    providers: Vec<(String, String)>,
    workers: Option<Vec<String>>,
    /// `--weights [site=]<file>`, repeatable: locally retrained providers'
    /// weights files, each resolvable by its version beside the build's
    /// providers.
    weights: Vec<String>,
}

/// Where the orbital files of a job go: molden and formatted checkpoint.
#[derive(Clone, Copy)]
struct OrbitalPaths<'a> {
    molden: Option<&'a Path>,
    fchk: Option<&'a Path>,
}

/// Where the active-space files of a job go: the FCIDUMP and the property
/// operators over the same orbitals.
#[derive(Clone, Copy)]
struct ActivePaths<'a> {
    fcidump: Option<&'a Path>,
    operators: Option<&'a Path>,
}

/// Where the model files of a job go: a downfold job's model as JSON and its
/// `H(R)` in the Wannier90 layout, and a solvated job's conductor surface
/// as a `.cosmo` file.
#[derive(Clone, Copy)]
struct ModelPaths<'a> {
    model: Option<&'a Path>,
    hr_dat: Option<&'a Path>,
    cosmo: Option<&'a Path>,
}

/// The value following a flag, or an error naming the flag.
///
/// Two refusals, and both used to be silent acceptances. A flag at the end of
/// the line has no value: the old parser mapped that to `None`, which is
/// indistinguishable from "not requested", so `--report` with nothing after it
/// exited 0 with no report and no complaint. And a value that is itself a flag
/// was swallowed: `--report --cancel-file` wrote the report to a file literally
/// named `--cancel-file` and left the cancel file unwatched.
fn flag_value<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, QError> {
    *i += 1;
    match args.get(*i).map(String::as_str) {
        None => Err(QError::InvalidInput {
            field: "argv".into(),
            message: format!("{flag} needs a value and none was given"),
        }),
        Some(value) if value.starts_with("--") => Err(QError::InvalidInput {
            field: "argv".into(),
            message: format!(
                "{flag} needs a value, but the next argument is the flag {value}; \
                 a real value starting with `--` can be written as ./{value}"
            ),
        }),
        Some(value) => Ok(value),
    }
}

/// Parse the arguments of `qemicore run`.
///
/// Separate from [`cmd_run`] so the parsing rules are testable without running
/// a calculation. Repeated flags are last-wins, deliberately: it is the
/// convention scripts rely on to override an earlier default.
fn parse_run_args(args: &[String]) -> Result<RunArgs, QError> {
    let mut request: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut report_path: Option<PathBuf> = None;
    let mut cancel_file: Option<PathBuf> = None;
    let mut memory_gib = DEFAULT_MEMORY_GIB;
    let mut stability: Option<String> = None;
    let mut grid: Option<String> = None;
    let mut store: Option<PathBuf> = None;
    let mut verification = None;
    let mut cube_dir: Option<PathBuf> = None;
    let mut molden: Option<PathBuf> = None;
    let mut fcidump: Option<PathBuf> = None;
    let mut fchk: Option<PathBuf> = None;
    let mut operators: Option<PathBuf> = None;
    let mut model: Option<PathBuf> = None;
    let mut hr_dat: Option<PathBuf> = None;
    let mut cosmo: Option<PathBuf> = None;
    let mut stream_detail = false;
    let mut overrides = RunOverrides::default();

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--request" | "-r" => request = Some(PathBuf::from(flag_value(args, &mut i, flag)?)),
            "--output" | "-o" => output = Some(PathBuf::from(flag_value(args, &mut i, flag)?)),
            "--report" => report_path = Some(PathBuf::from(flag_value(args, &mut i, flag)?)),
            "--cancel-file" => cancel_file = Some(PathBuf::from(flag_value(args, &mut i, flag)?)),
            // Optional at every layer: without it the run is exactly
            // what it was before a store existed.
            "--store" => store = Some(PathBuf::from(flag_value(args, &mut i, flag)?)),
            "--verify-cache" => {
                verification = Some(qemicore::workflow::store::Verification::default());
            }
            "--verify-cache-every" => {
                let value = flag_value(args, &mut i, flag)?;
                let every = value.parse::<u64>().map_err(|_| QError::InvalidInput {
                    field: "argv".into(),
                    message: format!("{flag} requires an integer from 1 through 1000000"),
                })?;
                verification = Some(qemicore::workflow::store::Verification::every(every)?);
            }
            // Which fields to render is in the request document, because it is
            // part of the calculation; where they land is here, because it is
            // not. The directory is created if it does not exist.
            "--cube-dir" => cube_dir = Some(PathBuf::from(flag_value(args, &mut i, flag)?)),
            // Sets `task.molden` in the request as well as naming the file:
            // the flag is the request, the way `--stability` is, and a caller
            // should not have to say it twice.
            "--molden" => molden = Some(PathBuf::from(flag_value(args, &mut i, flag)?)),
            // Likewise sets `task.fcidump` and names the file: the
            // active-space Hamiltonian the job used, for the quantum verbs.
            "--fcidump" => fcidump = Some(PathBuf::from(flag_value(args, &mut i, flag)?)),
            // Likewise `task.fchk`: the orbitals as a formatted checkpoint.
            "--fchk" => fchk = Some(PathBuf::from(flag_value(args, &mut i, flag)?)),
            // Likewise `task.operators`: property operators over the active
            // orbitals of the FCIDUMP, for `estimate --properties`.
            "--operators" => operators = Some(PathBuf::from(flag_value(args, &mut i, flag)?)),
            // Likewise add their format to `cell.downfold.export` and name
            // the file: the downfolded model of a cell and its `H(R)`.
            "--model" => model = Some(PathBuf::from(flag_value(args, &mut i, flag)?)),
            "--hr-dat" => hr_dat = Some(PathBuf::from(flag_value(args, &mut i, flag)?)),
            // Likewise sets method.continuum.conductor.export_cosmo and names
            // the file: the conductor-limit surface of a solvated job.
            "--cosmo" => cosmo = Some(PathBuf::from(flag_value(args, &mut i, flag)?)),
            // Carried as strings and validated by the resolver, not here: the
            // flag is one of two ways to set these — the job document is the
            // other — and a check that only one path performs is a check the
            // other path does not get.
            "--stability" => stability = Some(flag_value(args, &mut i, flag)?.to_string()),
            "--grid" => grid = Some(flag_value(args, &mut i, flag)?.to_string()),
            // Deliberately a mode rather than a bare `--verbose`: the default
            // must stay the exact stream Qemica already parses, and naming the
            // modes makes the compatible one the one you get by saying nothing.
            "--stream" => stream_detail = stream_mode(flag_value(args, &mut i, flag)?)?,
            "--memory-gib" => memory_gib = memory_ceiling(flag_value(args, &mut i, flag)?)?,
            "--provider" | "--workers" | "--weights" => {
                override_flag(args, &mut i, &mut overrides)?;
            }
            other => {
                return Err(QError::InvalidInput {
                    field: "argv".into(),
                    message: format!("unexpected argument {other:?}"),
                });
            }
        }
        i += 1;
    }

    let (Some(request), Some(output)) = (request, output) else {
        return Err(QError::InvalidInput {
            field: "argv".into(),
            message: "both --request and --output are required".into(),
        });
    };
    if verification.is_some() && store.is_none() {
        return Err(QError::InvalidInput {
            field: "argv".into(),
            message: "cache verification requires --store".into(),
        });
    }
    Ok(RunArgs {
        request,
        output,
        report_path,
        cancel_file,
        memory_gib,
        stability,
        grid,
        stream_detail,
        store,
        verification,
        cube_dir,
        molden,
        fchk,
        fcidump,
        operators,
        model,
        hr_dat,
        cosmo,
        overrides,
    })
}

/// The value of `--stream`: whether partial results are streamed.
fn stream_mode(value: &str) -> Result<bool, QError> {
    match value {
        "summary" => Ok(false),
        "partial" => Ok(true),
        other => Err(QError::InvalidInput {
            field: "argv".into(),
            message: format!("--stream takes summary or partial; got {other:?}"),
        }),
    }
}

/// `--provider` or `--workers` at `args[*i]`, into `overrides`.
fn override_flag(
    args: &[String],
    i: &mut usize,
    overrides: &mut RunOverrides,
) -> Result<(), QError> {
    let flag = args[*i].clone();
    let value = flag_value(args, i, &flag)?;
    if flag == "--provider" {
        // Who decides an adaptive step: written into task.providers, and so
        // into the run id.
        overrides.providers.push(provider_flag(value)?);
    } else if flag == "--weights" {
        // A retrained guess: the job names its version; the file's hash goes
        // into the cache key, not the run id.
        overrides.weights.push(value.to_owned());
    } else {
        // Replaces engine.workers: the addresses a batch script learns only
        // once its allocation exists (`qemicore submit`).
        overrides.workers = Some(
            value
                .split(',')
                .map(str::trim)
                .filter(|w| !w.is_empty())
                .map(str::to_owned)
                .collect(),
        );
    }
    Ok(())
}

/// The value of `--memory-gib`: a positive whole number of gibibytes.
fn memory_ceiling(value: &str) -> Result<u64, QError> {
    match value.parse::<u64>() {
        Ok(gib) if gib > 0 => Ok(gib),
        _ => Err(QError::InvalidInput {
            field: "argv".into(),
            message: format!("--memory-gib needs a positive integer; got {value:?}"),
        }),
    }
}

fn parse_model_args(args: &[String]) -> Result<(RunArgs, Option<PathBuf>), QError> {
    let mut filtered = Vec::new();
    let mut model_store = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--model-store" {
            model_store = Some(PathBuf::from(flag_value(args, &mut i, "--model-store")?));
        } else {
            filtered.push(args[i].clone());
        }
        i += 1;
    }
    let parsed = parse_run_args(&filtered)?;
    if parsed.report_path.is_some()
        || parsed.stability.is_some()
        || parsed.grid.is_some()
        || parsed.store.is_some()
        || parsed.cube_dir.is_some()
        || parsed.molden.is_some()
        || parsed.fcidump.is_some()
        || parsed.fchk.is_some()
        || parsed.operators.is_some()
        || parsed.model.is_some()
        || parsed.hr_dat.is_some()
        || parsed.cosmo.is_some()
    {
        return Err(QError::InvalidInput {
            field: "argv".into(),
            message:
                "model-run accepts only request/output, memory-gib, cancel-file, stream and model-store flags"
                    .into(),
        });
    }
    Ok((parsed, model_store))
}

fn cmd_model_run(args: &[String]) -> std::process::ExitCode {
    let (p, model_store) = match parse_model_args(args) {
        Ok(p) => p,
        Err(e) => return exit_for(&e),
    };
    let ctx = Ctx::new()
        .with_memory_limit(p.memory_gib.saturating_mul(1 << 30))
        .with_progress(Arc::new(JsonlProgress {
            detail: p.stream_detail,
        }));
    let _watcher = match cancel::watch(&ctx, p.cancel_file) {
        Ok(w) => w,
        Err(e) => return exit_for(&e),
    };
    match model_file(&ctx, &p.request, &p.output, model_store.as_deref()) {
        Ok(code) => std::process::ExitCode::from(u8::try_from(code).unwrap_or(70)),
        Err(e) => exit_for(&e),
    }
}

fn model_file(
    ctx: &Ctx,
    request: &Path,
    output: &Path,
    store: Option<&Path>,
) -> Result<i32, QError> {
    use qemicore::workflow::model_document::{MAX_REQUEST_BYTES, RESULT_SCHEMA, execute_json};
    use std::io::Read;
    // Protect the input from both the result path and write_atomic's sibling.
    let mut temp_name = output.file_name().unwrap_or_default().to_os_string();
    temp_name.push(".part");
    let temp = output.with_file_name(temp_name);
    if let Some(store) = store {
        protect_model_store_paths(store, &[request, output, &temp])?;
    }
    if let Ok(input) = std::fs::canonicalize(request) {
        for destination in [output, temp.as_path()] {
            if std::fs::canonicalize(destination).is_ok_and(|p| p == input) {
                return Err(QError::InvalidInput {
                    field: "argv.output".into(),
                    message: "model result or temporary path aliases the request".into(),
                });
            }
        }
    }
    clear_stale(output, None)?;
    let result = guard("model-run", || {
        let mut text = String::new();
        let file = std::fs::File::open(request)
            .map_err(|e| QError::io(request.display().to_string(), &e))?;
        file.take(u64::try_from(MAX_REQUEST_BYTES + 1).unwrap_or(u64::MAX))
            .read_to_string(&mut text)
            .map_err(|e| QError::io(request.display().to_string(), &e))?;
        if let Some(path) = store {
            let mut store = qemicore::workflow::model_store::ModelStore::open(ctx, path)?;
            qemicore::workflow::model_document::execute_json_cached(
                ctx,
                &text,
                &mut store,
                Some(output),
            )
        } else {
            execute_json(ctx, &text)
        }
    });
    let (document, code) = match result {
        Ok(execution) => (execution.document, execution.exit_code),
        Err(error) => {
            let code = error.exit_code();
            let document = serde_json::json!({ "schema": RESULT_SCHEMA,
                "model_status": "unvalidated-model", "status": "fail", "content_hash": null,
                "data": null, "error_code": error.code(), "error": error })
            .to_string();
            (document, code)
        }
    };
    write_atomic(output, document.as_bytes())?;
    Ok(code)
}

// Resolve existing symlinks and nonexistent filenames against real parents.
// Check both spelling and real DB location: SQLite sidecars must never be
// cleared as stale output or overwritten by the atomic result writer.
fn protect_model_store_paths(store: &Path, protected: &[&Path]) -> Result<(), QError> {
    protect_store_paths(store, protected, "argv.model-store")
}

fn protect_store_paths(store: &Path, protected: &[&Path], field: &str) -> Result<(), QError> {
    fn resolved(path: &Path) -> Result<PathBuf, QError> {
        if let Ok(path) = std::fs::canonicalize(path) {
            return Ok(path);
        }
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let parent = std::fs::canonicalize(parent)
            .map_err(|e| QError::io(path.display().to_string(), &e))?;
        Ok(parent.join(path.file_name().unwrap_or_default()))
    }
    let real = resolved(store)?;
    for base in [store, real.as_path()] {
        for suffix in ["", "-journal", "-wal", "-shm"] {
            let mut path = base.as_os_str().to_os_string();
            path.push(suffix);
            let target = resolved(Path::new(&path))?;
            for protected in protected {
                let same_path = resolved(protected)? == target;
                #[cfg(unix)]
                let same_file = {
                    use std::os::unix::fs::MetadataExt;
                    match (std::fs::metadata(protected), std::fs::metadata(&target)) {
                        (Ok(a), Ok(b)) => a.dev() == b.dev() && a.ino() == b.ino(),
                        _ => false,
                    }
                };
                #[cfg(not(unix))]
                let same_file = false;
                if same_path || same_file {
                    return Err(QError::InvalidInput {
                        field: field.into(),
                        message:
                            "SQLite store or sidecar aliases request/result/temporary/export path"
                                .into(),
                    });
                }
            }
        }
    }
    Ok(())
}

fn protect_run_store_paths(args: &RunArgs) -> Result<(), QError> {
    let Some(store) = args.store.as_deref() else {
        return Ok(());
    };
    let mut paths = vec![args.request.clone()];
    for path in std::iter::once(&args.output).chain(args.report_path.as_ref()) {
        paths.push(path.clone());
        let mut name = path.file_name().unwrap_or_default().to_os_string();
        name.push(".part");
        paths.push(path.with_file_name(name));
    }
    paths.extend(args.molden.iter().cloned());
    paths.extend(args.fcidump.iter().cloned());
    paths.extend(args.fchk.iter().cloned());
    paths.extend(args.operators.iter().cloned());
    paths.extend(args.model.iter().cloned());
    paths.extend(args.hr_dat.iter().cloned());
    paths.extend(args.cosmo.iter().cloned());
    let refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    protect_store_paths(store, &refs, "argv.store")
}

/// Refuse an output or report path that is the request itself.
///
/// `clear_stale` unlinks the outputs and their `.part` siblings before the
/// request is read, so `run -r job.json -o job.json` deleted the job and then
/// wrote the resulting IO failure over it. Checked with or without `--store`.
/// A destination that is only a link *to* the request is left alone: unlinking
/// it does not touch the request.
fn protect_run_request(args: &RunArgs) -> Result<(), QError> {
    // The directory entry `remove_file` unlinks: parent resolved, name kept.
    fn entry(path: &Path) -> Option<PathBuf> {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let parent = std::fs::canonicalize(parent).ok()?;
        Some(parent.join(path.file_name()?))
    }
    // No readable request, nothing to protect: reading it reports the failure.
    let Ok(real) = std::fs::canonicalize(&args.request) else {
        return Ok(());
    };
    let named = entry(&args.request);
    for path in std::iter::once(&args.output).chain(args.report_path.as_ref()) {
        let mut partial = path.file_name().unwrap_or_default().to_os_string();
        partial.push(".part");
        let sibling = path.with_file_name(partial);
        for destination in [path.as_path(), sibling.as_path()] {
            let same_file = !destination.is_symlink()
                && std::fs::canonicalize(destination).is_ok_and(|p| p == real);
            if same_file || (named.is_some() && entry(destination) == named) {
                return Err(QError::InvalidInput {
                    field: "argv.output".into(),
                    message: "result, report or temporary path aliases the request".into(),
                });
            }
        }
    }
    Ok(())
}

fn cmd_run(args: &[String]) -> std::process::ExitCode {
    let parsed = match parse_run_args(args) {
        Ok(parsed) => parsed,
        Err(error) => return exit_for(&error),
    };
    // Refuse aliases before stale-output cleanup can unlink a database or its
    // live WAL. Share the model-store symlink/hard-link checks.
    if let Err(error) = protect_run_store_paths(&parsed) {
        return exit_for(&error);
    }
    // The request likewise, with or without a store: the same cleanup runs
    // before the request is read.
    if let Err(error) = protect_run_request(&parsed) {
        return exit_for(&error);
    }
    let RunArgs {
        request,
        output,
        report_path,
        cancel_file,
        memory_gib,
        stability,
        grid,
        stream_detail,
        store,
        verification,
        cube_dir,
        molden,
        fchk,
        fcidump,
        operators,
        model,
        hr_dat,
        cosmo,
        overrides,
    } = parsed;

    let memory_limit = memory_gib.saturating_mul(1 << 30);
    let ctx = Ctx::new()
        .with_progress(Arc::new(JsonlProgress {
            detail: stream_detail,
        }))
        .with_memory_limit(memory_limit);

    // Watch for cancellation before any work starts, so a request that arrives
    // during the integrals is honoured rather than missed. The guard stops the
    // watcher on drop; the CLI holds it until after the outputs are written.
    let _watcher = match cancel::watch(&ctx, cancel_file) {
        Ok(guard) => guard,
        Err(error) => return exit_for(&error),
    };

    // Clear any output left by a previous run *before* starting work.
    //
    // Cooperative cancellation writes a result file, but a hard kill —
    // `SIGKILL`, an OOM killer, a second Ctrl-C, a GUI force-quit — cannot.
    // Nothing after this point runs, so whatever is on disk is what the caller
    // reads. Measured: a `SIGKILL` mid-run used to leave the *previous* job's
    // `result.json` in place, parsing cleanly with `status: ok` and a different
    // molecule's energy. A GUI has no way to tell that from a real answer.
    // Absence it can tell: no file means the engine died without reporting.
    if let Err(error) = clear_stale(&output, report_path.as_deref()) {
        return exit_for(&error);
    }

    // A failure still produces a result file: the GUI must be able to show why.
    // A *panic* would not, so the calculation runs inside an unwind barrier that
    // turns it into an ordinary `INTERNAL` result. Without it a bug would exit
    // 101 with a Rust backtrace and no file at all — the one outcome a
    // subprocess-spawning GUI cannot interpret.
    let overrides = RunOverrides {
        stability,
        grid,
        ..overrides
    };
    let result = match run_guarded(
        &ctx,
        &request,
        store.as_deref(),
        cube_dir.as_deref(),
        OrbitalPaths {
            molden: molden.as_deref(),
            fchk: fchk.as_deref(),
        },
        ActivePaths {
            fcidump: fcidump.as_deref(),
            operators: operators.as_deref(),
        },
        ModelPaths {
            model: model.as_deref(),
            hr_dat: hr_dat.as_deref(),
            cosmo: cosmo.as_deref(),
        },
        verification,
        &overrides,
    ) {
        Ok(result) => result,
        Err(error) => {
            // The request may not even have parsed; a remediation needs the job
            // it patches, so it is offered only when there is one. Read by the
            // container `execute` read it by, or a TOML request offers none.
            let remediation = std::fs::read_to_string(&request)
                .ok()
                .and_then(|text| JobSpec::from_container(&request, &text).ok())
                .map_or_else(Vec::new, |spec| {
                    qemicore::workflow::remediation::for_error(&error, &spec)
                });
            let mut failed = CalcResult::failed(
                qemicore::workflow::run_info(&ctx, "unknown", 0.0),
                String::new(),
                error,
            );
            failed.remediation = remediation;
            failed
        }
    };

    // Writing the outputs is part of the job, not an afterthought. If the result
    // file cannot be written the run has *not* succeeded, however well the
    // arithmetic went: a caller that trusts a zero exit code would go on to read
    // a missing file — or worse, a stale one left by an earlier run.
    if let Err(error) = write_outputs(&result, &output, report_path.as_deref()) {
        return exit_for(&error);
    }

    match &result.error {
        Some(error) => exit_for(error),
        None => std::process::ExitCode::SUCCESS,
    }
}

/// Run the calculation, converting a panic into a structured error.
fn run_guarded(
    ctx: &Ctx,
    request: &Path,
    store: Option<&Path>,
    cube_dir: Option<&Path>,
    orbitals: OrbitalPaths<'_>,
    active: ActivePaths<'_>,
    model: ModelPaths<'_>,
    verification: Option<qemicore::workflow::store::Verification>,
    overrides: &RunOverrides,
) -> Result<CalcResult, QError> {
    guard("cli/run", || {
        execute(
            ctx,
            request,
            store,
            cube_dir,
            orbitals,
            active,
            model,
            verification,
            overrides,
        )
    })
}

/// Run `f`, turning a panic into [`QError::Internal`].
///
/// A panic is a bug, and bugs happen — but crossing the process boundary as
/// exit 101 with a Rust backtrace gives a subprocess-spawning GUI nothing it can
/// act on and no result file at all. Converting it to an ordinary error keeps
/// the engine contract's promise that *every* run produces a result file saying
/// what happened.
///
/// This does not pretend the bug did not occur: the code is `INTERNAL`, which
/// the published catalogue documents as "never the caller's fault".
fn guard<T>(location: &str, f: impl FnOnce() -> Result<T, QError>) -> Result<T, QError> {
    // The default hook prints a backtrace to stderr, which is the channel the
    // GUI parses as JSONL progress. Replace it for the duration.
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(|info| {
        eprintln!("qemicore: internal error: {info}");
    }));
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    std::panic::set_hook(previous);

    outcome.unwrap_or_else(|payload| {
        let detail = payload
            .downcast_ref::<&str>()
            .map(|s| (*s).to_string())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "panic with a non-string payload".to_string());
        Err(QError::Internal {
            location: location.to_string(),
            message: format!("panic: {detail}"),
        })
    })
}

fn execute(
    ctx: &Ctx,
    request: &Path,
    store: Option<&Path>,
    cube_dir: Option<&Path>,
    orbitals: OrbitalPaths<'_>,
    active: ActivePaths<'_>,
    model: ModelPaths<'_>,
    verification: Option<qemicore::workflow::store::Verification>,
    overrides: &RunOverrides,
) -> Result<CalcResult, QError> {
    let text = std::fs::read_to_string(request)
        .map_err(|e| QError::io(request.display().to_string(), &e))?;
    // Container chosen by extension, then by content. A `.toml` request is the
    // hand-authoring shape and a `.json` one is the sidecar the GUI
    // writes; both deserialize into the same `JobSpec`, so nothing downstream
    // knows which arrived.
    let mut spec = JobSpec::from_container(request, &text)?;
    name_providers(&mut spec, &overrides.providers)?;
    if let Some(workers) = &overrides.workers {
        spec.engine.workers.clone_from(workers);
    }
    // The providers the job names, resolved by the facade's registry (with
    // a locally retrained guess beside it under --weights); none for a job
    // that names none, which then runs exactly as before.
    let providers = resolve_providers(ctx, &spec, &overrides.weights)?;
    // The flag overrides the document. Writing it into the spec rather than
    // passing it alongside is the whole point: from here on there is one
    // channel into the engine, and it is the one that gets hashed.
    if let Some(mode) = overrides.stability.as_deref() {
        spec.engine
            .stability
            .get_or_insert_with(Default::default)
            .mode = Some(mode.to_string());
    }
    if let Some(preset) = overrides.grid.as_deref() {
        // Replaces the whole block rather than merging into it: `--grid fine`
        // asks for the fine grid, not for the fine preset with whatever
        // overrides the document happened to carry.
        spec.engine.grid = Some(qemicore::common::schema::job::GridSpec {
            preset: Some(preset.to_string()),
            ..qemicore::common::schema::job::GridSpec::default()
        });
    }
    // Opened here rather than once per process because a `run` is one job:
    // holding the connection across a job that does not use it would be a file
    // lock for nothing.
    // `--molden` is the request and the destination at once; a document that
    // asks on its own still needs the flag to say where.
    if orbitals.molden.is_some() {
        spec.task.molden = true;
    }
    // `--fchk` and `--fcidump` likewise.
    if orbitals.fchk.is_some() {
        spec.task.fchk = true;
    }
    if active.fcidump.is_some() {
        spec.task.fcidump = true;
    }
    // `--operators` too. Which families to write is the document's to say;
    // one that says nothing gets the default set, written into the request
    // so that it is what is hashed.
    if active.operators.is_some() && spec.task.operators.is_none() {
        spec.task.operators = Some(qemicore::common::schema::job::OperatorsSpec {
            families: qemicore::workflow::multireference::default_operator_families(),
            origin: None,
            units: "atomic".into(),
        });
    }
    // `--model` and `--hr-dat` likewise: each adds its format to
    // `cell.downfold.export`, which is hashed, and names the file, which is not.
    request_model_exports(&mut spec, model)?;
    let model_json = downfold_export(&spec, "json");
    let model_hr = downfold_export(&spec, "hr_dat");
    let cosmo = cosmo_export(&spec);
    if verification.is_some()
        && (!spec.task.cubes.is_empty()
            || spec.task.molden
            || spec.task.fchk
            || spec.task.fcidump
            || spec.task.operators.is_some()
            || model_json
            || model_hr
            || cosmo)
    {
        return Err(QError::InvalidInput {
            field: "cache.verification".into(),
            message: "cache verification does not support cube, molden, checkpoint, FCIDUMP, \
                      operator, downfolded-model or .cosmo exports, which bypass the cache"
                .into(),
        });
    }
    // Exports are asked for in the document and *placed* on the command line,
    // which is the same split `--output` and `--report` already use: what to
    // compute is part of the calculation and gets hashed, where to put it is a
    // property of this invocation and must not be.
    if !spec.task.cubes.is_empty()
        || spec.task.molden
        || spec.task.fchk
        || spec.task.fcidump
        || spec.task.operators.is_some()
        || model_json
        || model_hr
        || cosmo
    {
        return execute_with_files(
            ctx,
            &spec,
            Destinations {
                store,
                cube_dir,
                orbitals,
                active,
                model,
            },
            &providers,
        );
    }

    match store {
        None => qemicore::workflow::execute_with(ctx, &spec, &providers),
        Some(path) => {
            let mut store = qemicore::workflow::store::SqliteStore::open(path)?;
            match verification {
                Some(policy) => qemicore::workflow::store::execute_cached_verified_providers(
                    ctx, &spec, &mut store, policy, &providers,
                ),
                None => qemicore::workflow::store::execute_cached_providers(
                    ctx,
                    &spec,
                    Some(&mut store),
                    &providers,
                ),
            }
        }
    }
}

/// Where the files a run writes beside its result go.
#[derive(Clone, Copy)]
struct Destinations<'a> {
    store: Option<&'a Path>,
    cube_dir: Option<&'a Path>,
    orbitals: OrbitalPaths<'a>,
    active: ActivePaths<'a>,
    model: ModelPaths<'a>,
}

/// Run a job that asks for files, and write each where its flag said.
fn execute_with_files(
    ctx: &Ctx,
    spec: &JobSpec,
    destinations: Destinations<'_>,
    providers: &qemicore::workflow::Providers,
) -> Result<CalcResult, QError> {
    let Destinations {
        store,
        cube_dir,
        orbitals: OrbitalPaths { molden, fchk },
        active: ActivePaths { fcidump, operators },
        model,
    } = destinations;
    let dir = match (spec.task.cubes.is_empty(), cube_dir) {
        (true, _) => None,
        (false, Some(dir)) => Some(dir),
        (false, None) => {
            return Err(QError::InvalidInput {
                field: "--cube-dir".into(),
                message: format!(
                    "the request asks for {} cube file(s) and no --cube-dir was given; \
                     the engine will not choose a directory to write into",
                    spec.task.cubes.len()
                ),
            });
        }
    };
    let molden_path = export_path(spec.task.molden, molden, "--molden", "a molden file")?;
    let fcidump_path = export_path(
        spec.task.fcidump,
        fcidump,
        "--fcidump",
        "an FCIDUMP (task.fcidump)",
    )?;
    let fchk_path = export_path(
        spec.task.fchk,
        fchk,
        "--fchk",
        "a formatted checkpoint (task.fchk)",
    )?;
    let operators_path = export_path(
        spec.task.operators.is_some(),
        operators,
        "--operators",
        "property operators (task.operators)",
    )?;
    let [model_path, hr_path, cosmo_path] = model_destinations(spec, model)?;
    let (mut result, exports) = qemicore::workflow::execute_exports_with(ctx, spec, providers)?;
    // Each file is recorded as it lands, so the manifest names exactly what
    // is on disk — a write that fails returns before its entry exists.
    let mut written = Vec::new();
    if let Some(dir) = dir {
        std::fs::create_dir_all(dir).map_err(|e| QError::io(dir.display().to_string(), &e))?;
        if let Some(store) = store {
            let paths: Vec<PathBuf> = exports
                .cubes
                .iter()
                .map(|cube| dir.join(&cube.name))
                .collect();
            let refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
            protect_store_paths(store, &refs, "argv.store")?;
        }
        // One cube per `task.cubes` entry, in that order, so the entry each
        // answers is read by position. A count that disagrees names no field
        // rather than a wrong one.
        let fields = (exports.cubes.len() == spec.task.cubes.len()).then_some(&spec.task.cubes);
        for (index, cube) in exports.cubes.iter().enumerate() {
            let path = dir.join(&cube.name);
            std::fs::write(&path, &cube.contents)
                .map_err(|e| QError::io(path.display().to_string(), &e))?;
            written.push(written_file(
                "cube",
                &path,
                fields.map(|f| f[index].clone()),
            ));
        }
    }
    if let (Some(path), Some(text)) = (molden_path, exports.molden.as_deref()) {
        std::fs::write(path, text).map_err(|e| QError::io(path.display().to_string(), &e))?;
        written.push(written_file("molden", path, None));
    }
    // Written only when the job produced one: a job that failed after
    // its run id existed has a result that says why, and no file.
    if let (Some(path), Some(text)) = (fcidump_path, exports.fcidump.as_deref()) {
        std::fs::write(path, text).map_err(|e| QError::io(path.display().to_string(), &e))?;
        written.push(written_file("fcidump", path, None));
    }
    // Likewise the checkpoint, the property operators and the files of a
    // downfolded model.
    for (kind, path, text) in [
        ("fchk", fchk_path, exports.fchk.as_deref()),
        ("operators", operators_path, exports.operators.as_deref()),
        ("model", model_path, exports.model_json.as_deref()),
        ("hr_dat", hr_path, exports.hr_dat.as_deref()),
        ("cosmo", cosmo_path, exports.cosmo.as_deref()),
    ] {
        if let (Some(path), Some(text)) = (path, text) {
            std::fs::write(path, text).map_err(|e| QError::io(path.display().to_string(), &e))?;
            written.push(written_file(kind, path, None));
        }
    }
    result.run.files = written;
    Ok(result)
}

/// One entry of `run.files`.
fn written_file(
    kind: &str,
    path: &Path,
    field: Option<String>,
) -> qemicore::common::schema::result::WrittenFile {
    qemicore::common::schema::result::WrittenFile {
        kind: kind.to_owned(),
        path: path.to_string_lossy().into_owned(),
        field,
    }
}

/// Whether the request lists `format` in `cell.downfold.export`.
/// Where the model files a request asks for go: the downfolded model as
/// JSON, its `H(R)`, and the conductor surface's `.cosmo` file, each refused
/// when asked for without its flag.
fn model_destinations<'a>(
    spec: &JobSpec,
    model: ModelPaths<'a>,
) -> Result<[Option<&'a Path>; 3], QError> {
    Ok([
        export_path(
            downfold_export(spec, "json"),
            model.model,
            "--model",
            "the downfolded model as JSON (cell.downfold.export)",
        )?,
        export_path(
            downfold_export(spec, "hr_dat"),
            model.hr_dat,
            "--hr-dat",
            "H(R) as _hr.dat (cell.downfold.export)",
        )?,
        export_path(
            cosmo_export(spec),
            model.cosmo,
            "--cosmo",
            "the conductor surface as a .cosmo file (method.continuum.conductor.export_cosmo)",
        )?,
    ])
}

/// Whether the request asks for the `.cosmo` file of its conductor surface.
fn cosmo_export(spec: &JobSpec) -> bool {
    spec.method
        .continuum
        .as_ref()
        .and_then(|c| c.conductor.as_ref())
        .and_then(|c| c.export_cosmo)
        == Some(true)
}

fn downfold_export(spec: &JobSpec, format: &str) -> bool {
    spec.cell
        .as_ref()
        .and_then(|cell| cell.downfold.as_ref())
        .and_then(|downfold| downfold.export.as_ref())
        .is_some_and(|export| export.iter().any(|e| e.eq_ignore_ascii_case(format)))
}

/// Write `--model` and `--hr-dat` into the request: each flag asks for its
/// file in `cell.downfold.export`, the way `--molden` sets `task.molden`;
/// and `--cosmo`, which sets `method.continuum.conductor.export_cosmo`
/// (the resolver refuses it on a job without a C-PCM or COSMO model).
fn request_model_exports(spec: &mut JobSpec, paths: ModelPaths<'_>) -> Result<(), QError> {
    if paths.cosmo.is_some() {
        spec.method
            .continuum
            .get_or_insert_with(Default::default)
            .conductor
            .get_or_insert_with(Default::default)
            .export_cosmo = Some(true);
    }
    for (path, format, flag) in [
        (paths.model, "json", "--model"),
        (paths.hr_dat, "hr_dat", "--hr-dat"),
    ] {
        if path.is_none() || downfold_export(spec, format) {
            continue;
        }
        let Some(cell) = spec.cell.as_mut() else {
            return Err(QError::InvalidInput {
                field: flag.into(),
                message: format!(
                    "{flag} writes the downfolded model of a plane-wave [cell] job \
                     (task.prop = \"downfold\"); this request has no cell"
                ),
            });
        };
        cell.downfold
            .get_or_insert(qemicore::common::schema::cell::DownfoldSpec {
                interactions: None,
                shells: None,
                exchange: None,
                screening: None,
                reference_path: None,
                coarser_mesh: None,
                export: None,
                frequencies: None,
                frequency_bands: None,
                real_frequencies: None,
                broadening_ha: None,
                coulomb: None,
            })
            .export
            .get_or_insert_with(Vec::new)
            .push(format.to_string());
    }
    Ok(())
}

/// Where a single-file export goes: the path its flag named when the request
/// asks for the file, nowhere when it does not, and a refusal when it asks
/// and no path was given — the engine does not choose a file name.
fn export_path<'a>(
    asked: bool,
    path: Option<&'a Path>,
    flag: &str,
    what: &str,
) -> Result<Option<&'a Path>, QError> {
    match (asked, path) {
        (false, _) => Ok(None),
        (true, Some(path)) => Ok(Some(path)),
        (true, None) => Err(QError::InvalidInput {
            field: flag.into(),
            message: format!(
                "the request asks for {what} and no {flag} <path> was given; the engine will \
                 not choose a file name"
            ),
        }),
    }
}

/// Delete outputs from an earlier run so a killed job cannot be mistaken for
/// this one.
///
/// A missing file is not an error — the usual case is that there is nothing
/// there. A file that exists and cannot be removed is, because the run would
/// then end with a stale artifact the caller believes is fresh.
fn clear_stale(output: &Path, report_path: Option<&Path>) -> Result<(), QError> {
    for path in std::iter::once(output).chain(report_path) {
        // The `.part` sibling too: a hard kill between `write` and `rename`
        // leaves one behind, and while it can never be *read* as a result, it
        // accumulates and a directory listing full of orphaned partials reads
        // as a bug report.
        let mut partial = path.file_name().unwrap_or_default().to_os_string();
        partial.push(".part");
        for path in [path.to_path_buf(), path.with_file_name(partial)] {
            match std::fs::remove_file(&path) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(QError::io(path.display().to_string(), &e)),
            }
        }
    }
    Ok(())
}

/// Write `result.json` and, when requested, `report.md`.
///
/// Both are required once asked for: silently skipping an artifact the caller
/// requested is the same class of failure as returning a wrong number.
fn write_outputs(
    result: &CalcResult,
    output: &Path,
    report_path: Option<&Path>,
) -> Result<(), QError> {
    write_atomic(output, result.to_json()?.as_bytes())?;

    if let Some(path) = report_path {
        write_atomic(path, report::markdown::render(result)?.as_bytes())?;
    }
    Ok(())
}

/// Write `bytes` to `path` so a reader sees either the old file or the whole new
/// one, never a half-written one.
///
/// `fs::write` truncates first and fills after, which leaves a window where the
/// file is short. Two things can land in that window: a second Ctrl-C, which
/// exits immediately without unwinding, and a GUI polling for the result. Both
/// would read a truncated JSON document. Writing to a sibling temporary and
/// renaming closes it — `rename` is atomic within a directory on every target
/// platform, which is why the temporary is a sibling and not in the system temp
/// directory (a cross-device rename is not atomic, and can fail outright).
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), QError> {
    let io = |e: &std::io::Error| QError::io(path.display().to_string(), e);

    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".part");
    let temp = path.with_file_name(name);

    // Written, synced, then renamed: without the sync, a host crash after the
    // rename can surface a zero-length `result.json` — the metadata survived
    // and the data did not — which violates the contract that the result file
    // is either absent or complete. Syncing the file is the part that matters;
    // directory sync is skipped as non-portable and the failure it prevents
    // (the rename itself lost) leaves no file rather than a corrupt one.
    {
        use std::io::Write;
        // Never follow an existing symlink or truncate a hard-linked input.
        // An occupied temporary path is refused, including a stale prior part.
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)
            .map_err(|e| io(&e))?;
        file.write_all(bytes).map_err(|e| io(&e))?;
        file.sync_all().map_err(|e| io(&e))?;
    }
    if let Err(e) = std::fs::rename(&temp, path) {
        // Leaving a `.part` behind would be its own small stale-file problem.
        let _ = std::fs::remove_file(&temp);
        return Err(io(&e));
    }
    Ok(())
}

/// Ask a campaign or store file which of its finished results match.
///
/// The queryable half of the content-hashed store, and the reason it exists is
/// this query: *every result in this campaign with error
/// below 1 kcal/mol*. Answering that by reading a directory of documents is the
/// parsing script the store was supposed to replace, so the error budget is
/// columns here and the filter is a flag.
///
/// Zero matches is a success. A query that answered "none" by failing would be
/// indistinguishable from a query that could not run.
/// `explain --db <file> --run <id> [--json]`: a finished calculation from a
/// store or campaign, as its report or as the stored document with its row.
fn cmd_explain(args: &[String]) -> std::process::ExitCode {
    // A recorded graph is a document of its own, found by its own id.
    if args.iter().any(|arg| arg == "--graph") {
        return graph::cmd_explain(args);
    }
    if let Some(at) = args
        .iter()
        .position(|arg| arg == "--code" || arg == "--result")
    {
        return explain_code_or_result(&args[at], args.get(at + 1).map(String::as_str));
    }
    let mut db: Option<PathBuf> = None;
    let mut run: Option<String> = None;
    let mut as_json = false;
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].clone();
        let parsed = match flag.as_str() {
            "--json" => {
                as_json = true;
                Ok(())
            }
            "--db" => flag_value(args, &mut i, "--db").map(|v| db = Some(PathBuf::from(v))),
            "--run" => flag_value(args, &mut i, "--run").map(|v| run = Some(v.to_owned())),
            other => Err(QError::InvalidInput {
                field: "argv".into(),
                message: format!(
                    "unexpected argument {other:?}; explain takes --db, --run and --json"
                ),
            }),
        };
        if let Err(error) = parsed {
            return exit_for(&error);
        }
        i += 1;
    }
    let (Some(db), Some(run)) = (db, run) else {
        return exit_for(&QError::InvalidInput {
            field: "argv".into(),
            message: "explain needs --db <file.qdb> and --run <id>".into(),
        });
    };
    let explained = match qemicore::workflow::explain::explain_run(&db, &run) {
        Ok(Some(explained)) => explained,
        Ok(None) => {
            return exit_for(&QError::InvalidInput {
                field: "--run".into(),
                message: format!(
                    "no finished calculation with run id {run:?} in {}; `qemicore query --db` lists them",
                    db.display()
                ),
            });
        }
        Err(error) => return exit_for(&error),
    };
    if as_json {
        return match serde_json::to_string_pretty(&explained) {
            Ok(text) => {
                println!("{text}");
                std::process::ExitCode::SUCCESS
            }
            Err(error) => exit_for(&QError::Internal {
                location: "cmd_explain".into(),
                message: format!("a stored document will not serialize: {error}"),
            }),
        };
    }
    match report::markdown::render(&explained.result) {
        Ok(text) => {
            println!("{text}");
            std::process::ExitCode::SUCCESS
        }
        Err(error) => exit_for(&error),
    }
}

/// `explain --code <C>` or `explain --result <file>`, as JSON.
fn explain_code_or_result(flag: &str, value: Option<&str>) -> std::process::ExitCode {
    let Some(value) = value else {
        return exit_for(&QError::InvalidInput {
            field: "argv".into(),
            message: format!("explain {flag} needs a value"),
        });
    };
    let document = if flag == "--code" {
        match qemicore::workflow::explain::explain_code(value) {
            Some(explained) => serde_json::to_value(explained),
            None => {
                return exit_for(&QError::InvalidInput {
                    field: "--code".into(),
                    message: format!(
                        "unknown code {value:?}; `qemicore codes` and `qemicore manual` list them"
                    ),
                });
            }
        }
    } else {
        let text = match std::fs::read_to_string(value) {
            Ok(text) => text,
            Err(e) => return exit_for(&QError::io(value, &e)),
        };
        match CalcResult::from_json(&text) {
            Ok(result) => {
                serde_json::to_value(qemicore::workflow::explain::explain_result(&result))
            }
            Err(error) => return exit_for(&error),
        }
    };
    match document.and_then(|d| serde_json::to_string_pretty(&d)) {
        Ok(text) => {
            println!("{text}");
            std::process::ExitCode::SUCCESS
        }
        Err(error) => exit_for(&QError::Internal {
            location: "cmd_explain".into(),
            message: error.to_string(),
        }),
    }
}

/// `manual [--json | --check <path>]`: the structured manual, in the style of
/// `codes`: printed, or byte-compared against a committed copy.
fn cmd_manual(args: &[String]) -> std::process::ExitCode {
    let rendered =
        match qemicore::workflow::manual::document(&manual_commands()).and_then(|document| {
            serde_json::to_string_pretty(&document).map_err(|e| QError::Internal {
                location: "cmd_manual".into(),
                message: e.to_string(),
            })
        }) {
            Ok(text) => format!("{text}\n"),
            Err(error) => return exit_for(&error),
        };
    match args.first().map(String::as_str) {
        None | Some("--json") => {
            print!("{rendered}");
            std::process::ExitCode::SUCCESS
        }
        Some("--check") => {
            let Some(path) = args.get(1) else {
                return exit_for(&QError::InvalidInput {
                    field: "argv".into(),
                    message: "manual --check needs a path".into(),
                });
            };
            let committed = std::fs::read_to_string(path).unwrap_or_default();
            if committed.replace("\r\n", "\n") == rendered {
                println!("qemicore: {path} is up to date");
                return std::process::ExitCode::SUCCESS;
            }
            eprintln!(
                "qemicore: {path} is stale. A command, tool, job field, property, method or code \
                 changed and the structured manual was not regenerated.\n  Run `qemicore manual \
                 --json > {path}` and commit the result."
            );
            std::process::ExitCode::from(2)
        }
        Some(other) => exit_for(&QError::InvalidInput {
            field: "argv".into(),
            message: format!("manual takes --json or --check <path>; got {other:?}"),
        }),
    }
}

/// `trajectory --request <job.json> --result <result.json> [--extxyz <file>]
/// [--continue <job.json>] [--steps <n>]`: what is done with a finished MD
/// job's result.
///
/// `--extxyz` writes the stored frames as extended XYZ with energies and
/// forces (`qemicore_workflow::md::extxyz`). `--continue` writes the job
/// that carries the trajectory on from `md.final_state`
/// (`qemicore_workflow::md::continuation`), with `--steps` further steps.
/// The request supplies what a result does not carry: the elements and the
/// job to continue.
fn cmd_trajectory(args: &[String]) -> std::process::ExitCode {
    const TAKES: &str = "trajectory takes --request, --result, --extxyz, --continue and --steps";
    let mut request: Option<PathBuf> = None;
    let mut result: Option<PathBuf> = None;
    let mut extxyz: Option<PathBuf> = None;
    let mut next: Option<PathBuf> = None;
    let mut steps: Option<usize> = None;
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].clone();
        let path = |i: &mut usize| flag_value(args, i, &flag).map(PathBuf::from);
        let parsed = match flag.as_str() {
            "--request" => path(&mut i).map(|v| request = Some(v)),
            "--result" => path(&mut i).map(|v| result = Some(v)),
            "--extxyz" => path(&mut i).map(|v| extxyz = Some(v)),
            "--continue" => path(&mut i).map(|v| next = Some(v)),
            "--steps" => flag_value(args, &mut i, "--steps").and_then(|v| {
                v.parse::<usize>()
                    .map(|n| steps = Some(n))
                    .map_err(|_| QError::InvalidInput {
                        field: "--steps".into(),
                        message: "--steps needs a whole number of steps".into(),
                    })
            }),
            other => Err(QError::InvalidInput {
                field: "argv".into(),
                message: format!("unexpected argument {other:?}; {TAKES}"),
            }),
        };
        if let Err(error) = parsed {
            return exit_for(&error);
        }
        i += 1;
    }
    let (Some(request), Some(result)) = (request, result) else {
        return exit_for(&QError::InvalidInput {
            field: "argv".into(),
            message: "trajectory needs --request <job.json> and --result <result.json>".into(),
        });
    };
    if extxyz.is_none() && next.is_none() {
        return exit_for(&QError::InvalidInput {
            field: "argv".into(),
            message: "trajectory writes nothing without --extxyz <file> or --continue <job.json>"
                .into(),
        });
    }
    if steps.is_some() && next.is_none() {
        return exit_for(&QError::InvalidInput {
            field: "--steps".into(),
            message: "--steps is the length of the continuation; give --continue <job.json>".into(),
        });
    }
    let read = |path: &Path| {
        std::fs::read_to_string(path).map_err(|e| QError::io(path.display().to_string(), &e))
    };
    let outcome = (|| -> Result<Vec<PathBuf>, QError> {
        let spec = JobSpec::from_json(&read(&request)?)?;
        let result = CalcResult::from_json(&read(&result)?)?;
        let mut written = Vec::new();
        if let Some(path) = extxyz {
            let text = qemicore::workflow::md::extxyz(&spec, &result)?;
            write_atomic(&path, text.as_bytes())?;
            written.push(path);
        }
        if let Some(path) = next {
            let job = qemicore::workflow::md::continuation(&spec, &result, steps)?;
            write_atomic(&path, job.to_json()?.as_bytes())?;
            written.push(path);
        }
        Ok(written)
    })();
    match outcome {
        Ok(written) => {
            for path in written {
                println!("{}", path.display());
            }
            std::process::ExitCode::SUCCESS
        }
        Err(error) => exit_for(&error),
    }
}

/// `answer-species --db <file> --run <id> --label <name> [--role <role>]
/// [--coefficient <n>]`: one species record of an answer job's `answer`
/// block, filled from a stored frequency result.
///
/// An answer job (`task.prop` = `rate`, `equilibrium`, `pka`, `redox`) reads
/// its thermochemistry from its own document and looks nothing up, so that
/// its run id is a hash of the numbers the answer was computed from. This is
/// the step that puts stored numbers into the document.
fn cmd_answer_species(args: &[String]) -> std::process::ExitCode {
    const TAKES: &str = "answer-species takes --db, --run, --label, --role and --coefficient";
    let mut db: Option<PathBuf> = None;
    let mut run: Option<String> = None;
    let mut label: Option<String> = None;
    let mut role: Option<String> = None;
    let mut coefficient: Option<i32> = None;
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].clone();
        let parsed = match flag.as_str() {
            "--db" => flag_value(args, &mut i, "--db").map(|v| db = Some(PathBuf::from(v))),
            "--run" => flag_value(args, &mut i, "--run").map(|v| run = Some(v.to_owned())),
            "--label" => flag_value(args, &mut i, "--label").map(|v| label = Some(v.to_owned())),
            "--role" => flag_value(args, &mut i, "--role").map(|v| role = Some(v.to_owned())),
            "--coefficient" => match args.get(i + 1).map(|v| v.parse::<i32>()) {
                // Read directly: a stoichiometric coefficient is as often
                // negative as not, and `-1` is a value, not a flag.
                Some(Ok(value)) => {
                    i += 1;
                    coefficient = Some(value);
                    Ok(())
                }
                _ => Err(QError::InvalidInput {
                    field: "--coefficient".into(),
                    message: "--coefficient needs a whole number, negative for a reactant".into(),
                }),
            },
            other => Err(QError::InvalidInput {
                field: "argv".into(),
                message: format!("unexpected argument {other:?}; {TAKES}"),
            }),
        };
        if let Err(error) = parsed {
            return exit_for(&error);
        }
        i += 1;
    }
    let (Some(db), Some(run), Some(label)) = (db, run, label) else {
        return exit_for(&QError::InvalidInput {
            field: "argv".into(),
            message: "answer-species needs --db <file.qdb>, --run <id> and --label <name>".into(),
        });
    };
    let explained = match qemicore::workflow::query::explain(&db, &run) {
        Ok(Some(explained)) => explained,
        Ok(None) => {
            return exit_for(&QError::InvalidInput {
                field: "--run".into(),
                message: format!(
                    "no finished calculation with run id {run:?} in {}; `qemicore query --db` lists them",
                    db.display()
                ),
            });
        }
        Err(error) => return exit_for(&error),
    };
    let record = match qemicore::workflow::answers::species_from_result(
        &explained.result,
        &label,
        role.as_deref(),
        coefficient,
    ) {
        Ok(record) => record,
        Err(error) => return exit_for(&error),
    };
    match serde_json::to_string_pretty(&record) {
        Ok(text) => {
            println!("{text}");
            std::process::ExitCode::SUCCESS
        }
        Err(error) => exit_for(&QError::Internal {
            location: "cmd_answer_species".into(),
            message: format!("a species record will not serialize: {error}"),
        }),
    }
}

fn cmd_query(args: &[String]) -> std::process::ExitCode {
    // The recorded graphs, not the calculations.
    if args.iter().any(|arg| arg == "--graphs") {
        return graph::cmd_query(args);
    }
    let (db, request, as_json) = match parse_query_args(args) {
        Ok(parsed) => parsed,
        Err(error) => return exit_for(&error),
    };
    let rows = match qemicore::workflow::query::query(&db, &request) {
        Ok(rows) => rows,
        Err(error) => return exit_for(&error),
    };
    if as_json {
        match serde_json::to_string_pretty(&rows) {
            Ok(text) => println!("{text}"),
            Err(error) => {
                return exit_for(&QError::Internal {
                    location: "cmd_query".into(),
                    message: format!("rows that came from serde will not serialize: {error}"),
                });
            }
        }
        return std::process::ExitCode::SUCCESS;
    }
    print_query_rows(&rows);
    std::process::ExitCode::SUCCESS
}

/// The table form: one line per result, and the columns a user filtered on.
fn print_query_rows(rows: &[qemicore::workflow::QueryRow]) {
    if rows.is_empty() {
        println!("no results match");
        return;
    }
    println!(
        "{:<8}  {:<22}  {:<10}  {:>18}  {:>11}  {:<14}  origin",
        "run", "level", "formula", "E(total)/Ha", "err/Ha", "dominant"
    );
    for row in rows {
        println!(
            "{:<8}  {:<22}  {:<10}  {:>18.9}  {:>11.3e}  {:<14}  {}",
            row.run_id,
            row.level,
            row.formula,
            row.e_total,
            row.unc_total,
            row.dominant.as_deref().unwrap_or("-"),
            row.origin
        );
    }
    println!("{} result(s)", rows.len());
}

/// Parse `query` arguments: `--db` is required, every filter is optional.
fn parse_query_args(args: &[String]) -> Result<(PathBuf, qemicore::workflow::Query, bool), QError> {
    let mut db: Option<PathBuf> = None;
    let mut request = qemicore::workflow::Query::default();
    let mut as_json = false;
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].clone();
        match flag.as_str() {
            "--json" => as_json = true,
            "--db" => db = Some(PathBuf::from(flag_value(args, &mut i, "--db")?.to_owned())),
            "--level" => request.level = Some(flag_value(args, &mut i, "--level")?.to_owned()),
            "--method" => request.method = Some(flag_value(args, &mut i, "--method")?.to_owned()),
            "--basis" => request.basis = Some(flag_value(args, &mut i, "--basis")?.to_owned()),
            "--formula" => {
                request.formula = Some(flag_value(args, &mut i, "--formula")?.to_owned());
            }
            "--experiment" => {
                request.experiment = Some(flag_value(args, &mut i, "--experiment")?.to_owned());
            }
            "--status" => request.status = Some(flag_value(args, &mut i, "--status")?.to_owned()),
            "--max-error" => {
                // The same parser `task.target` uses, so the unit a user writes
                // in a job is the unit they write in a query.
                let text = flag_value(args, &mut i, "--max-error")?.to_owned();
                request.max_uncertainty = Some(qemicore::workflow::contract::parse_target(&text)?);
            }
            "--dominant" => {
                let text = flag_value(args, &mut i, "--dominant")?.to_owned();
                request.dominant = Some(parse_tag("--dominant", &text)?);
            }
            "--confidence" => {
                let text = flag_value(args, &mut i, "--confidence")?.to_owned();
                request.confidence = Some(parse_tag("--confidence", &text)?);
            }
            "--origin" => request.origin = Some(flag_value(args, &mut i, "--origin")?.to_owned()),
            "--has-block" => {
                request.has_block = Some(flag_value(args, &mut i, "--has-block")?.to_owned());
            }
            "--after" => {
                let text = flag_value(args, &mut i, "--after")?.to_owned();
                request.after = Some(text.parse::<i64>().map_err(|_| QError::InvalidInput {
                    field: "argv".into(),
                    message: format!("--after wants an integer sequence, got {text:?}"),
                })?);
            }
            "--limit" => {
                let text = flag_value(args, &mut i, "--limit")?.to_owned();
                request.limit = Some(text.parse::<usize>().map_err(|_| QError::InvalidInput {
                    field: "argv".into(),
                    message: format!("--limit wants a non-negative integer, got {text:?}"),
                })?);
            }
            other => {
                return Err(QError::InvalidInput {
                    field: "argv".into(),
                    message: format!("unexpected argument {other:?} to `query`"),
                });
            }
        }
        i += 1;
    }
    let db = db.ok_or_else(|| QError::InvalidInput {
        field: "argv".into(),
        message: "`query` needs --db <file.qdb>".into(),
    })?;
    Ok((db, request, as_json))
}

/// Read one of the schema's enum spellings, refusing with the list.
///
/// Deserialized rather than matched, so the words a user types are exactly the
/// words a result document prints — a second table of names here would drift
/// from the schema the moment a kind was added.
fn parse_tag<T: serde::de::DeserializeOwned>(flag: &str, text: &str) -> Result<T, QError> {
    serde_json::from_value::<T>(serde_json::Value::String(text.to_ascii_lowercase())).map_err(
        |_| QError::InvalidInput {
            field: "argv".into(),
            message: format!(
                "{flag} does not take {text:?}; it takes one of the spellings a \
                 result document uses, which `qemicore capabilities` lists"
            ),
        },
    )
}

/// `qemicore worker [--listen ADDR] [--memory-gib N] [--cancel-file <path>]`:
/// serve the tiles of distributed Fock builds until cancelled. The session
/// token is read from `QEMICORE_DIST_TOKEN`, never from the command line, so
/// it does not show in a process listing. Without `--memory-gib` the worker's
/// budget has no ceiling; a batch script gives it the run's
/// (`qemicore submit --memory-gib`).
fn cmd_worker(args: &[String]) -> std::process::ExitCode {
    let mut listen = "127.0.0.1:0".to_string();
    let mut cancel_file = None;
    let mut memory_gib = None;
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let value = match flag {
            "--listen" | "--cancel-file" | "--memory-gib" => match flag_value(args, &mut i, flag) {
                Ok(value) => value.to_owned(),
                Err(error) => return exit_for(&error),
            },
            other => {
                return exit_for(&QError::InvalidInput {
                    field: "argv".into(),
                    message: format!("worker: unknown argument {other:?}"),
                });
            }
        };
        match flag {
            "--listen" => listen = value,
            "--memory-gib" => match memory_ceiling(&value) {
                Ok(gib) => memory_gib = Some(gib),
                Err(error) => return exit_for(&error),
            },
            _ => cancel_file = Some(PathBuf::from(value)),
        }
        i += 1;
    }
    let ctx = match memory_gib {
        Some(gib) => Ctx::new().with_memory_limit(gib.saturating_mul(1 << 30)),
        None => Ctx::new(),
    };
    let _watcher = match cancel::watch(&ctx, cancel_file) {
        Ok(guard) => guard,
        Err(error) => return exit_for(&error),
    };
    match qemicore::workflow::distributed::worker(&ctx, &listen, &mut std::io::stdout()) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => exit_for(&error),
    }
}

fn exit_for(error: &QError) -> std::process::ExitCode {
    eprintln!("qemicore: {} — {error}", error.code());
    // Exit codes are u8 at the process boundary; 130 (cancelled) and below fit.
    std::process::ExitCode::from(u8::try_from(error.exit_code()).unwrap_or(70))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_verification_flags_require_store_validate_bounds_and_are_last_wins() {
        assert!(parse_run_args(&strings(&["-r", "in", "-o", "out", "--verify-cache"])).is_err());
        for value in ["0", "1000001", "bad", "-1", "--verify-cache"] {
            assert!(
                parse_run_args(&strings(&[
                    "-r",
                    "in",
                    "-o",
                    "out",
                    "--store",
                    "cache",
                    "--verify-cache-every",
                    value
                ]))
                .is_err()
            );
        }
        let args = strings(&[
            "-r",
            "in",
            "-o",
            "out",
            "--store",
            "cache",
            "--verify-cache",
            "--verify-cache-every",
            "7",
        ]);
        assert_eq!(
            parse_run_args(&args)
                .unwrap()
                .verification
                .unwrap()
                .sample_every(),
            7
        );
        let mut args = args;
        args.push("--verify-cache".into());
        assert_eq!(
            parse_run_args(&args)
                .unwrap()
                .verification
                .unwrap()
                .sample_every(),
            1
        );
        assert!(parse_model_args(&args).is_err());
    }

    #[test]
    fn model_run_rejects_physical_job_and_store_flags() {
        for (flag, value) in [
            ("--store", "x.qdb"),
            ("--grid", "fine"),
            ("--stability", "check"),
            ("--report", "x.md"),
            ("--cube-dir", "x"),
            ("--molden", "x.molden"),
            ("--fcidump", "x.fcidump"),
            ("--fchk", "x.fchk"),
            ("--operators", "x.operators.json"),
            ("--model", "x.json"),
            ("--hr-dat", "x_hr.dat"),
            ("--cosmo", "x.cosmo"),
        ] {
            let args = strings(&["-r", "in.json", "-o", "out.json", flag, value]);
            assert!(parse_model_args(&args).is_err());
        }
        assert!(
            parse_model_args(&strings(&[
                "-r",
                "in.json",
                "-o",
                "out.json",
                "--stream",
                "partial",
                "--memory-gib",
                "1"
            ]))
            .is_ok()
        );
    }

    #[test]
    fn model_store_flag_is_explicit_and_model_only() {
        let args = strings(&[
            "-r",
            "in.json",
            "-o",
            "out.json",
            "--model-store",
            "models.sqlite",
        ]);
        let (_, store) = parse_model_args(&args).unwrap();
        assert_eq!(store, Some(PathBuf::from("models.sqlite")));
        assert!(parse_run_args(&args).is_err());
        assert!(
            parse_model_args(&strings(&[
                "-r",
                "in.json",
                "-o",
                "out.json",
                "--model-store"
            ]))
            .is_err()
        );
    }

    #[test]
    fn model_store_paths_protect_request_result_and_sqlite_sidecars() {
        let root = std::env::temp_dir().join(format!(
            "qemicore-model-paths-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&root).unwrap();
        let store = root.join("models.sqlite");
        let request = root.join("request.json");
        let output = root.join("result.json");
        std::fs::write(&request, "preserve request").unwrap();
        std::fs::write(&output, "preserve result").unwrap();
        assert!(protect_model_store_paths(&store, &[&request, &output]).is_ok());
        for suffix in ["", "-journal", "-wal", "-shm"] {
            let target = root.join(format!("models.sqlite{suffix}"));
            assert!(protect_model_store_paths(&store, &[&target]).is_err());
        }
        let ctx = Ctx::new();
        for conflicting in [&request, &output] {
            assert!(model_file(&ctx, &request, &output, Some(conflicting)).is_err());
            assert_eq!(
                std::fs::read_to_string(&request).unwrap(),
                "preserve request"
            );
            assert_eq!(std::fs::read_to_string(&output).unwrap(), "preserve result");
        }
        let part = root.join("result.json.part");
        assert!(model_file(&ctx, &request, &output, Some(&part)).is_err());
        assert_eq!(std::fs::read_to_string(&output).unwrap(), "preserve result");
        #[cfg(unix)]
        {
            std::fs::write(&store, "preserve store").unwrap();
            let alias = root.join("alias.sqlite");
            std::os::unix::fs::symlink(&store, &alias).unwrap();
            assert!(protect_model_store_paths(&alias, &[&store]).is_err());
            assert!(protect_model_store_paths(&alias, &[&root.join("models.sqlite-wal")]).is_err());
            assert!(protect_model_store_paths(&store, &[&alias]).is_err());
            let hard_alias = root.join("hard-alias.sqlite");
            std::fs::hard_link(&request, &hard_alias).unwrap();
            assert!(model_file(&ctx, &request, &output, Some(&hard_alias)).is_err());
            assert_eq!(
                std::fs::read_to_string(&request).unwrap(),
                "preserve request"
            );
            assert_eq!(std::fs::read_to_string(&output).unwrap(), "preserve result");
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn atomic_result_refuses_existing_temporary_files_and_hard_links() {
        let root = std::env::temp_dir().join(format!(
            "qemicore-atomic-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&root).unwrap();
        let request = root.join("request.json");
        let output = root.join("result.json");
        let part = root.join("result.json.part");
        std::fs::write(&request, "preserve this input").unwrap();
        std::fs::hard_link(&request, &part).unwrap();
        assert!(write_atomic(&output, b"new result").is_err());
        assert_eq!(
            std::fs::read_to_string(&request).unwrap(),
            "preserve this input"
        );
        assert_eq!(
            std::fs::read_to_string(&part).unwrap(),
            "preserve this input"
        );
        assert!(!output.exists());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn model_file_writes_success_and_failure_without_external_data() {
        let root = std::env::temp_dir().join(format!(
            "qemicore-model-document-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&root).unwrap();
        let request = root.join("request.json");
        let output = root.join("result.json");
        let document = serde_json::json!({ "schema": qemicore::workflow::model_document::REQUEST_SCHEMA,
            "model_status": "unvalidated-model", "atoms": [{"z":1,"position":[0.0,0.0,0.0]}, {"z":1,"position":[0.0,0.0,1.4]}],
            "charge":0, "multiplicity":1, "basis_qbas": qemicore::basis::loader::STO3G_TEXT,
            "ecps":[], "task":{"kind":"gradient"} }).to_string();
        std::fs::write(&request, &document).unwrap();
        let ctx = Ctx::new().with_memory_limit(128 << 20);
        assert_eq!(model_file(&ctx, &request, &output, None).unwrap(), 0);
        let got: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&output).unwrap()).unwrap();
        assert_eq!(got["status"], "ok");
        assert!(got["content_hash"].as_str().is_some_and(|s| s.len() == 64));
        assert_eq!(std::fs::read_to_string(&request).unwrap(), document);
        assert!(model_file(&ctx, &request, &request, None).is_err());
        assert_eq!(std::fs::read_to_string(&request).unwrap(), document);
        std::fs::write(&request, "{malformed}").unwrap();
        assert_ne!(model_file(&ctx, &request, &output, None).unwrap(), 0);
        let got: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&output).unwrap()).unwrap();
        assert_eq!(got["status"], "fail");
        assert_eq!(got["error_code"], "INVALID_INPUT");
        assert!(got["content_hash"].is_null());
        assert!(!root.join("result.json.part").exists());
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// Stale-output cleanup runs before the request is read, so an output,
    /// report or `.part` path that is the request is refused first.
    #[test]
    fn run_refuses_an_output_or_report_that_is_the_request() {
        let root = std::env::temp_dir().join(format!(
            "qemicore-run-alias-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&root).unwrap();
        let request = root.join("job.json");
        let partial = root.join("result.json.part");
        let output = root.join("result.json");
        std::fs::write(&request, "preserve request").unwrap();
        std::fs::write(&partial, "preserve request").unwrap();
        let (job, part, out) = (
            request.to_str().unwrap(),
            partial.to_str().unwrap(),
            output.to_str().unwrap(),
        );
        let parsed = |parts: &[&str]| parse_run_args(&strings(parts)).unwrap();
        assert!(protect_run_request(&parsed(&["-r", job, "-o", out])).is_ok());
        let refused = protect_run_request(&parsed(&["-r", job, "-o", job])).unwrap_err();
        assert_eq!(refused.code(), "INVALID_INPUT");
        assert!(protect_run_request(&parsed(&["-r", job, "-o", out, "--report", job])).is_err());
        assert!(protect_run_request(&parsed(&["-r", part, "-o", out])).is_err());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_panic_becomes_a_structured_internal_error() {
        let err = guard("test", || -> Result<(), QError> { panic!("deliberate") })
            .expect_err("panic must be converted, not propagated");
        assert_eq!(err.code(), "INTERNAL");
        assert_eq!(err.exit_code(), 70);
        assert!(err.to_string().contains("deliberate"), "detail lost: {err}");
    }

    #[test]
    fn a_panic_with_a_formatted_message_keeps_its_detail() {
        let err = guard("test", || -> Result<(), QError> {
            panic!("index {} out of range", 42)
        })
        .expect_err("must convert");
        assert!(err.to_string().contains("42"), "detail lost: {err}");
    }

    #[test]
    fn the_guard_is_transparent_when_nothing_panics() {
        assert_eq!(guard("test", || Ok(7)).expect("passes through"), 7);
        let err = guard("test", || -> Result<i32, QError> {
            Err(QError::Cancelled { stage: "x".into() })
        })
        .expect_err("ordinary errors pass through unchanged");
        assert_eq!(err.code(), "CANCELLED");
    }

    fn strings(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|s| (*s).to_string()).collect()
    }

    /// A flag with no value is an error naming the flag, never a silent no-op.
    #[test]
    fn a_trailing_flag_without_a_value_is_refused() {
        for flags in [
            &["-r", "in.json", "-o", "out.json", "--report"][..],
            &["-r", "in.json", "-o", "out.json", "--cancel-file"],
            &["-r", "in.json", "-o", "out.json", "--stability"],
            &["-r", "in.json", "-o", "out.json", "--grid"],
            &["-r", "in.json", "-o", "out.json", "--memory-gib"],
            &["-r"],
        ] {
            let error = parse_run_args(&strings(flags))
                .err()
                .unwrap_or_else(|| panic!("{flags:?}: must be refused"));
            assert_eq!(error.code(), "INVALID_INPUT");
            assert!(
                error.to_string().contains(flags.last().unwrap()),
                "the error must name the flag: {error}"
            );
        }
    }

    /// A flag cannot be eaten as another flag's value.
    ///
    /// `--report --cancel-file` used to write the report to a file literally
    /// named `--cancel-file` and leave the cancel file unwatched.
    #[test]
    fn a_flag_is_not_swallowed_as_a_value() {
        let error = parse_run_args(&strings(&[
            "-r",
            "in.json",
            "-o",
            "out.json",
            "--report",
            "--cancel-file",
            "stop.txt",
        ]))
        .expect_err("must refuse");
        assert!(
            error.to_string().contains("--report") && error.to_string().contains("--cancel-file"),
            "the error must name both flags: {error}"
        );
    }

    /// The happy path still parses, including short aliases.
    #[test]
    fn a_complete_argument_list_parses() {
        let parsed = parse_run_args(&strings(&[
            "-r",
            "in.json",
            "-o",
            "out.json",
            "--report",
            "report.md",
            "--stability",
            "off",
            "--grid",
            "fine",
            "--memory-gib",
            "8",
        ]))
        .expect("valid arguments");
        assert_eq!(parsed.request, PathBuf::from("in.json"));
        assert_eq!(parsed.output, PathBuf::from("out.json"));
        assert_eq!(parsed.report_path, Some(PathBuf::from("report.md")));
        assert_eq!(parsed.stability.as_deref(), Some("off"));
        assert_eq!(parsed.grid.as_deref(), Some("fine"));
        assert_eq!(parsed.memory_gib, 8);
    }

    /// The memory error quotes what was typed, not Rust debug formatting.
    ///
    /// It used to print `got Some("0")`.
    #[test]
    fn the_memory_error_quotes_the_value_plainly() {
        let error = parse_run_args(&strings(&["-r", "a", "-o", "b", "--memory-gib", "0"]))
            .expect_err("zero is refused");
        let message = error.to_string();
        assert!(message.contains("\"0\""), "{message}");
        assert!(
            !message.contains("Some("),
            "debug formatting leaked: {message}"
        );
    }
}
