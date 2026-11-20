//! `qemicore serve`: the engine's operations over the Model Context Protocol,
//! JSON-RPC 2.0 on stdin and stdout, one message per
//! line.
//!
//! The protocol is a rendering; the operations are the API. What each tool
//! means — its arguments, its documents, the guardrails it passes through —
//! is `qemicore_workflow::surface`, a library module, so an agent that embeds
//! the library, an agent that shells out to the CLI subcommands and an agent
//! that speaks MCP are the same user and meet the same refusals. This file is
//! the transport: the line protocol, the job thread, progress and
//! cancellation notifications.
//!
//! Guardrails, because agents loop, are the library's
//! (`qemicore_workflow::guardrails`): per-call and per-session ceilings on
//! wall time, memory, jobs and store growth, and the interface's rate and
//! concurrency limits, every one with a finite default stated in
//! `capabilities`. The engine enforces compute policy only; what an agent may
//! ask is its framework's business.
//!
//! Only stdout carries protocol messages. Diagnostics go to stderr, as they
//! do for `run`, and so does progress unless the client asked for it on the
//! protocol: a `run` or `graph` call carrying `_meta.progressToken` gets its
//! progress as `notifications/progress` on stdout while the job runs.
//!
//! # A job runs beside the loop, not inside it
//!
//! Stdin is read on its own thread and a `run` or a `graph` executes on
//! another, so the loop keeps reading while a job runs. That is what lets
//! `notifications/cancelled` arrive mid-run and reach the job's context token
//! — the job unwinds through the ordinary path and answers with a `CANCELLED`
//! document, as every cancellation must. One job at a time: a tool
//! call that arrives during a run is admitted against the rate and
//! concurrency ceilings at once — refused at once if they refuse it — and
//! otherwise waits its turn and is answered after, in order; `ping` is
//! answered at once, since a client that cannot tell a busy server from a
//! dead one will kill it.

use std::collections::VecDeque;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use qemicore::common::QError;
use qemicore::common::ctx::{Ctx, Progress, ProgressSink};
use qemicore::common::report::jsonl;
use qemicore::workflow::guardrails::{Limits, Permit, SystemClock};
use qemicore::workflow::surface::{Answer, Call, Failure, Surface, error_response};
use serde_json::{Value, json};

use crate::{JsonlProgress, exit_for, flag_value};

/// The build's providers, and with `--weights` the retrained providers
/// beside them under their versions.
fn registry(
    weights: &[String],
) -> Result<Arc<dyn qemicore::workflow::providers::Registry>, QError> {
    Ok(if weights.is_empty() {
        Arc::new(qemicore::providers::Learned)
    } else {
        Arc::new(crate::local_registry(&Ctx::new(), weights)?)
    })
}

pub(crate) fn cmd_serve(args: &[String]) -> std::process::ExitCode {
    let (args, weights) = match crate::take_weights(args) {
        Ok(taken) => taken,
        Err(error) => return exit_for(&error),
    };
    let (limits, store, http) = match parse_args(&args) {
        Ok(parsed) => parsed,
        Err(error) => return exit_for(&error),
    };
    let registry = match registry(&weights) {
        Ok(registry) => registry,
        Err(error) => return exit_for(&error),
    };
    if let Some(options) = http {
        return crate::http::serve(&options, limits, store, crate::manual_commands(), registry);
    }
    let surface = match Surface::new(limits, Arc::new(SystemClock::new()), store) {
        Ok(surface) => surface
            .with_commands(crate::manual_commands())
            .with_registry(registry),
        Err(error) => return exit_for(&error),
    };
    let out: Out = Arc::new(Mutex::new(std::io::stdout()));
    let limits = surface.session().limits();
    let show = |value: Option<u64>| value.map_or("unlimited".to_owned(), |n| n.to_string());
    eprintln!(
        "qemicore serve: MCP over stdio; {} s per job, {} GiB, {} jobs, {} jobs/min, {} calls/min",
        limits.call_seconds,
        limits.session_memory_bytes >> 30,
        show(limits.session_jobs),
        show(limits.jobs_per_minute),
        show(limits.requests_per_minute),
    );

    let incoming = read_stdin();

    let mut inflight: Option<InFlight> = None;
    let mut queued: VecDeque<Queued> = VecDeque::new();
    let mut eof = false;
    loop {
        // A job that finished answers its request, then the queue moves. The
        // handle is asked as well as the flag: a thread that panicked never
        // sets the flag, and its request would wait on it forever.
        if inflight
            .as_ref()
            .is_some_and(|job| job.done.load(Ordering::Acquire) || job.handle.is_finished())
        {
            let job = inflight.take().expect("checked above");
            if write_line(&out, &finished(job)).is_err() {
                break;
            }
            continue;
        }
        if inflight.is_none() {
            if let Some(next) = queued.pop_front() {
                if dispatch(&next.message, next.permit, &surface, &out, &mut inflight).is_err() {
                    break;
                }
                continue;
            }
            if eof {
                break;
            }
        }

        let next = if eof {
            // Input is closed and a job is still running: wait for it.
            std::thread::sleep(Duration::from_millis(50));
            continue;
        } else if inflight.is_some() {
            match incoming.recv_timeout(Duration::from_millis(50)) {
                Ok(next) => next,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => None,
            }
        } else {
            incoming.recv().unwrap_or(None)
        };
        let Some(line) = next else {
            eof = true;
            continue;
        };
        if line.trim().is_empty() {
            continue;
        }
        let message: Value = match serde_json::from_str(&line) {
            Ok(message) => message,
            Err(error) => {
                let response =
                    error_response(&Value::Null, -32700, &format!("parse error: {error}"));
                if write_line(&out, &response).is_err() {
                    break;
                }
                continue;
            }
        };
        let outcome = match &inflight {
            None => admit_then(&message, &surface, &out, |permit| {
                dispatch(&message, permit, &surface, &out, &mut inflight)
            }),
            Some(job) => during_run(&message, job, &surface, &out, &mut queued),
        };
        if outcome.is_err() {
            break;
        }
    }
    std::process::ExitCode::SUCCESS
}

/// Stdin on its own thread, so the loop can watch a running job and the
/// input at once. `None` is end of input.
fn read_stdin() -> mpsc::Receiver<Option<String>> {
    let (lines, incoming) = mpsc::channel::<Option<String>>();
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            match line {
                Ok(line) => {
                    if lines.send(Some(line)).is_err() {
                        return;
                    }
                }
                Err(error) => {
                    eprintln!("qemicore serve: stdin: {error}");
                    break;
                }
            }
        }
        let _ = lines.send(None);
    });
    incoming
}

/// A message waiting for the running job, with the slot its admission took.
struct Queued {
    message: Value,
    permit: Option<Permit>,
}

/// Whether a message is a tool call with an id, which the interface's rate
/// and concurrency ceilings apply to.
fn is_tool_call(message: &Value) -> bool {
    message.get("id").is_some()
        && message.get("method").and_then(Value::as_str) == Some("tools/call")
}

/// Admit a tool call against the interface's ceilings, answering a refusal at
/// once; anything else passes with no permit.
fn admit_then(
    message: &Value,
    surface: &Surface,
    out: &Out,
    then: impl FnOnce(Option<Permit>) -> std::io::Result<()>,
) -> std::io::Result<()> {
    if !is_tool_call(message) {
        return then(None);
    }
    match surface.admit() {
        Ok(permit) => then(Some(permit)),
        Err(refusal) => write_line(out, &tool_response(&message["id"], &refusal)),
    }
}

fn tool_response(id: &Value, answer: &Answer) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": answer.content()})
}

/// The response for a job whose thread has finished.
fn finished(job: InFlight) -> Value {
    let answer = job.handle.join().unwrap_or_else(|_| {
        job.failure.answer(
            &job.ctx,
            QError::Internal {
                location: "serve::run".into(),
                message: "the job's thread panicked".into(),
            },
        )
    });
    drop(job.permit);
    tool_response(&job.id, &answer)
}

/// A message that arrived while a job runs: a cancellation for that job
/// reaches its token, a `ping` is answered at once, a tool call is admitted
/// or refused at once and waits if admitted, anything else waits.
/// `Err` means stdout is gone.
fn during_run(
    message: &Value,
    job: &InFlight,
    surface: &Surface,
    out: &Out,
    queued: &mut VecDeque<Queued>,
) -> std::io::Result<()> {
    let method = message.get("method").and_then(Value::as_str).unwrap_or("");
    if method == "notifications/cancelled" {
        // Only the running request can be cancelled; anything else the
        // notification names has finished or never started, and the protocol
        // says to ignore it.
        let requested = message
            .get("params")
            .and_then(|p| p.get("requestId"))
            .cloned()
            .unwrap_or(Value::Null);
        if requested == job.id {
            job.ctx.cancel_token().cancel();
        }
        Ok(())
    } else if method == "ping" && message.get("id").is_some() {
        write_line(
            out,
            &json!({"jsonrpc": "2.0", "id": message["id"], "result": {}}),
        )
    } else {
        let to_queue = message.clone();
        admit_then(message, surface, out, |permit| {
            queued.push_back(Queued {
                message: to_queue,
                permit,
            });
            Ok(())
        })
    }
}

/// Stack of the job thread: 64 MiB, the figure the workspace's debug test
/// runs need (`RUST_MIN_STACK`), so a served job never depends on the
/// environment for it.
const JOB_STACK_BYTES: usize = 64 << 20;

/// Stdout, shared by the loop and a running job's progress sink.
type Out = Arc<Mutex<std::io::Stdout>>;

/// A job running beside the loop.
struct InFlight {
    /// The request's id, which its response and a cancellation both name.
    id: Value,
    /// The job's context, for the cancellation token.
    ctx: Ctx,
    /// How to answer if the thread dies: a failed document for a job, an
    /// error document for a graph.
    failure: Failure,
    /// Set by the thread as its last act, so the loop never blocks on `join`.
    /// A thread that panics never sets it; the loop asks `handle` for that.
    done: Arc<AtomicBool>,
    handle: std::thread::JoinHandle<Answer>,
    /// The call's slot against the concurrency ceiling, held until answered.
    permit: Option<Permit>,
}

/// Progress as `notifications/progress`, for a client that sent a token.
///
/// The `message` is the same JSONL line stderr would carry, so a client that
/// parsed the stream before can parse the notification now; `progress` is
/// the fraction when a stage knows one and the iteration otherwise.
struct McpProgress {
    token: Value,
    out: Out,
}

impl ProgressSink for McpProgress {
    fn emit(&self, progress: &Progress) {
        let Some(message) = jsonl::line(progress, false) else {
            return;
        };
        let mut params = json!({"progressToken": self.token, "message": message});
        match (progress.fraction, progress.iteration) {
            (Some(fraction), _) => {
                params["progress"] = json!(fraction);
                params["total"] = json!(1.0);
            }
            (None, Some(iteration)) => params["progress"] = json!(iteration),
            (None, None) => params["progress"] = json!(0),
        }
        let notification =
            json!({"jsonrpc": "2.0", "method": "notifications/progress", "params": params});
        // A client that stopped reading is a client that will get no
        // response either; nothing to do about it here.
        let _ = write_line(&self.out, &notification);
    }
}

/// Handle one message with no job running: answer it, or start the job it
/// asks for. `Err` means stdout is gone.
fn dispatch(
    message: &Value,
    permit: Option<Permit>,
    surface: &Surface,
    out: &Out,
    inflight: &mut Option<InFlight>,
) -> std::io::Result<()> {
    // A message with no id is a notification: none gets a response, and a
    // `run` sent as one does not run — a job nobody can see the result of is
    // a job nobody asked for.
    let Some(id) = message.get("id").cloned() else {
        return Ok(());
    };
    let Some(method) = message.get("method").and_then(Value::as_str) else {
        return write_line(
            out,
            &error_response(&id, -32600, "invalid request: no method"),
        );
    };
    if method != "tools/call" {
        // The surface answers every other method the same way for every
        // transport.
        return match surface.handle(message) {
            Some(response) => write_line(out, &response),
            None => Ok(()),
        };
    }
    let params = message.get("params").cloned().unwrap_or(Value::Null);
    let Some(name) = params.get("name").and_then(Value::as_str) else {
        return write_line(out, &error_response(&id, -32602, "tools/call needs a name"));
    };
    let arguments = params.get("arguments").cloned().unwrap_or(json!({}));
    match surface.call(name, &arguments) {
        Err((code, text)) => write_line(out, &error_response(&id, code, &text)),
        Ok(Call::Answer(answer)) => {
            drop(permit);
            write_line(out, &tool_response(&id, &answer))
        }
        Ok(Call::Run(run)) => {
            let token = params
                .get("_meta")
                .and_then(|meta| meta.get("progressToken"))
                .cloned();
            let sink: Arc<dyn ProgressSink> = match token {
                Some(token) => Arc::new(McpProgress {
                    token,
                    out: Arc::clone(out),
                }),
                None => Arc::new(JsonlProgress { detail: false }),
            };
            let ctx = run.context().with_progress(sink);
            let failure = run.failure();
            let done = Arc::new(AtomicBool::new(false));
            let spawned = {
                let ctx = ctx.clone();
                let done = Arc::clone(&done);
                // The engine's deepest call chains need more than the 2 MiB a
                // spawned thread gets by default (in a debug build above all);
                // the main thread's size, not a guess per job.
                std::thread::Builder::new()
                    .name("qemicore-serve-job".into())
                    .stack_size(JOB_STACK_BYTES)
                    .spawn(move || {
                        let answer = run.execute(&ctx);
                        done.store(true, Ordering::Release);
                        answer
                    })
            };
            let handle = match spawned {
                Ok(handle) => handle,
                Err(error) => {
                    let answer = failure.answer(
                        &ctx,
                        QError::Internal {
                            location: "serve::run".into(),
                            message: format!("cannot start the job's thread: {error}"),
                        },
                    );
                    drop(permit);
                    return write_line(out, &tool_response(&id, &answer));
                }
            };
            *inflight = Some(InFlight {
                id,
                ctx,
                failure,
                done,
                handle,
                permit,
            });
            Ok(())
        }
    }
}

fn write_line(out: &Out, message: &Value) -> std::io::Result<()> {
    let mut stdout = out
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    writeln!(stdout, "{message}")?;
    stdout.flush()
}

fn argv(message: String) -> QError {
    QError::InvalidInput {
        field: "argv".into(),
        message,
    }
}

/// The session's ceilings and store from the command line: a `--limits`
/// document first, wherever it appears, then each flag over it.
fn parse_args(
    args: &[String],
) -> Result<(Limits, Option<PathBuf>, Option<crate::http::HttpOptions>), QError> {
    let mut limits = Limits::default();
    if let Some(at) = args.iter().position(|a| a == "--limits") {
        let path = args
            .get(at + 1)
            .ok_or_else(|| argv("--limits needs a path".into()))?;
        let text = std::fs::read_to_string(path).map_err(|e| QError::io(path, &e))?;
        limits = serde_json::from_str(&text).map_err(|e| QError::InvalidInput {
            field: "--limits".into(),
            message: format!("{path}: {e}"),
        })?;
    }
    let mut store = None;
    let mut http: Option<String> = None;
    let mut allow_remote = false;
    let mut call_memory_given = false;
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].clone();
        match flag.as_str() {
            "--limits" => {
                flag_value(args, &mut i, "--limits")?;
            }
            "--max-seconds" => {
                limits.call_seconds = seconds(flag_value(args, &mut i, &flag)?, &flag)?;
            }
            "--max-session-seconds" => {
                limits.session_seconds =
                    lifted(flag_value(args, &mut i, &flag)?, |t| seconds(t, &flag))?;
            }
            "--max-jobs" => {
                limits.session_jobs =
                    lifted(flag_value(args, &mut i, &flag)?, |t| positive(t, &flag))?;
            }
            "--max-jobs-per-minute" => {
                limits.jobs_per_minute =
                    lifted(flag_value(args, &mut i, &flag)?, |t| positive(t, &flag))?;
            }
            "--max-requests-per-minute" => {
                limits.requests_per_minute =
                    lifted(flag_value(args, &mut i, &flag)?, |t| positive(t, &flag))?;
            }
            "--max-concurrent-calls" => {
                limits.concurrent_calls = positive(flag_value(args, &mut i, &flag)?, &flag)?;
            }
            "--memory-gib" => {
                limits.session_memory_bytes = gib(flag_value(args, &mut i, &flag)?, &flag)?;
            }
            "--call-memory-gib" => {
                limits.call_memory_bytes = gib(flag_value(args, &mut i, &flag)?, &flag)?;
                call_memory_given = true;
            }
            "--max-call-disk-mib" => {
                limits.call_disk_bytes = mib(flag_value(args, &mut i, &flag)?, &flag)?;
            }
            "--max-disk-mib" => {
                limits.session_disk_bytes =
                    lifted(flag_value(args, &mut i, &flag)?, |t| mib(t, &flag))?;
            }
            "--store" => {
                store = Some(PathBuf::from(flag_value(args, &mut i, "--store")?));
            }
            "--http" => http = Some(flag_value(args, &mut i, "--http")?.to_owned()),
            "--allow-remote" => allow_remote = true,
            other => return Err(argv(format!("unknown flag {other:?} for serve"))),
        }
        i += 1;
    }
    // `--memory-gib` alone sets the session's ceiling and the default call's,
    // as it always has; a call may still ask for less.
    if !call_memory_given && args.iter().any(|a| a == "--memory-gib") {
        limits.call_memory_bytes = limits.session_memory_bytes;
    }
    limits.validate()?;
    if allow_remote && http.is_none() {
        return Err(argv(
            "--allow-remote is read with --http and by nothing else".into(),
        ));
    }
    let http = http.map(|address| crate::http::HttpOptions {
        address,
        allow_remote,
    });
    Ok((limits, store, http))
}

/// `unlimited`, which lifts a ceiling explicitly, or a value.
fn lifted<T>(
    text: &str,
    parse: impl FnOnce(&str) -> Result<T, QError>,
) -> Result<Option<T>, QError> {
    if text.eq_ignore_ascii_case("unlimited") {
        Ok(None)
    } else {
        parse(text).map(Some)
    }
}

fn positive(text: &str, flag: &str) -> Result<u64, QError> {
    match text.parse::<u64>() {
        Ok(n) if n >= 1 => Ok(n),
        _ => Err(argv(format!(
            "{flag} wants a positive integer, got {text:?}"
        ))),
    }
}

fn seconds(text: &str, flag: &str) -> Result<f64, QError> {
    match text.parse::<f64>() {
        Ok(s) if s.is_finite() && s > 0.0 => Ok(s),
        _ => Err(argv(format!(
            "{flag} wants a positive number of seconds, got {text:?}"
        ))),
    }
}

fn gib(text: &str, flag: &str) -> Result<u64, QError> {
    positive(text, flag)?
        .checked_mul(1 << 30)
        .ok_or_else(|| argv(format!("{flag} {text} GiB does not fit in 64 bits")))
}

fn mib(text: &str, flag: &str) -> Result<u64, QError> {
    positive(text, flag)?
        .checked_mul(1 << 20)
        .ok_or_else(|| argv(format!("{flag} {text} MiB does not fit in 64 bits")))
}
