//! `qemicore record`, `replay`, `capsule` and `sbom`: the command line of
//! the time capsule.
//!
//! The work is `qemicore_workflow::replay`'s; this file is argument parsing,
//! files and exit codes, like the rest of the binary.
//!
//! ```text
//! qemicore record  --request h2o.toml --output h2o.record.json
//! qemicore replay  h2o.record.json
//! qemicore replay  result.json --request h2o.toml
//! qemicore replay  --db campaign.qdb --run 4d995401
//! qemicore capsule refresh --requests <dir> --archive <dir>
//! qemicore capsule verify  --archive <dir>
//! qemicore sbom > qemicore.sbom.json
//! ```
//!
//! # Exit codes
//!
//! A replay that reproduces its record exits 0. One that runs and differs
//! exits 20, the `NUMERIC` class — the same code `run --verify-cache` gives a
//! cached result that does not match its recomputation, because it is the
//! same finding. A record that cannot be replayed is refused with the exit
//! code of the refusal (2 for the `replay.*` refusals). `capsule verify`
//! exits 20 when an entry that had to replay bitwise did not, and 0 when the
//! only differences are findings from other releases or platforms, which it
//! prints.
//!
//! # Where output goes
//!
//! The report — or the SBOM — is the standard output, so it can be piped, or
//! the `--output` file, written atomically. The one-line verdict for a
//! person is on standard error.

use std::path::{Path, PathBuf};

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::workflow::replay::{self, Options, capsule, sbom};

use crate::{
    DEFAULT_MEMORY_GIB, cancel, exit_for, flag_value, guard, memory_ceiling, write_atomic,
};

/// The usage of the four commands, for `qemicore help`.
pub(crate) const USAGE: &str =
    "  qemicore record --request <in.toml|in.json> --output <record.json>
                 [--memory-gib <N>]
                            run a job (or a quantum request) and write a
                            replay record: the resolved request, its result,
                            and the release identity and platform of this
                            build. Wall time is recorded as zero, so two
                            records of one request are the same bytes
  qemicore replay <record.json | result.json> [--request <in.toml|in.json>]
                 [--across-releases] [--output <report.json>]
  qemicore replay --db <file.qdb> --run <id> [--request <in.toml|in.json>]
                 [--across-releases] [--output <report.json>]
                            run a recorded calculation again and compare
                            bit for bit: exit 0 when identical, 20 with the
                            differing JSON pointers, both values and the
                            distance in ulp when not. A result file names its
                            request by id only, so it needs --request (a
                            record embeds it; a campaign container holds it).
                            A record of another release is refused, naming
                            both, unless --across-releases. The replay runs
                            under the memory ceiling the record names
  qemicore capsule refresh --requests <dir> --archive <dir> [--seal]
                 [--replace-unsealed] [--memory-gib <N>]
                            record every request of a directory into
                            <archive>/<release identity>/<platform>/ with an
                            index of hashes. An existing sample is never
                            overwritten: a sealed one (a release's) not at
                            all, a development one only with
                            --replace-unsealed
  qemicore capsule verify --archive <dir> [--require-release]
                 [--output <report.json>]
                            replay every archived record: this build's own
                            sample must be bitwise identical (exit 20 if
                            not); other releases' and platforms' samples are
                            replayed and their differences reported.
                            --require-release fails when the archive holds no
                            sample of this release
  qemicore sbom [--scope binary|workspace] [--timestamp <YYYY-MM-DDThh:mm:ssZ>]
                 [--output <file>]
                            this build's software bill of materials, as
                            CycloneDX 1.5 JSON, from the lock file compiled
                            into it: packages with purl and registry
                            checksum, the dependency graph, the vendored
                            data sets. Byte-stable: no timestamp unless
                            --timestamp or SOURCE_DATE_EPOCH gives one
";

fn argv(message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: "argv".into(),
        message: message.into(),
    }
}

/// Print to standard output, or write `--output` atomically.
fn emit(text: &str, output: Option<&Path>) -> Result<(), QError> {
    let Some(path) = output else {
        print!("{text}");
        return Ok(());
    };
    // A previous report at the path is replaced; a leftover partial is not
    // something `write_atomic` will write through.
    match std::fs::remove_file(path) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(QError::io(path.display().to_string(), &e)),
    }
    write_atomic(path, text.as_bytes())
}

fn read(path: &Path) -> Result<String, QError> {
    std::fs::read_to_string(path).map_err(|e| QError::io(path.display().to_string(), &e))
}

fn read_request(path: &Path) -> Result<JobSpec, QError> {
    JobSpec::from_container(path, &read(path)?)
}

/// The exit status of a comparison that ran: 0, or the `NUMERIC` class.
fn differs(what: &str, message: String) -> std::process::ExitCode {
    exit_for(&QError::Numeric {
        operation: what.into(),
        message,
    })
}

fn finish(outcome: Result<std::process::ExitCode, QError>) -> std::process::ExitCode {
    outcome.unwrap_or_else(|error| exit_for(&error))
}

// ───────────────────────────── record ─────────────────────────────

/// `qemicore record`.
pub(crate) fn cmd_record(args: &[String]) -> std::process::ExitCode {
    finish(record(args))
}

fn record(args: &[String]) -> Result<std::process::ExitCode, QError> {
    let mut request: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut memory_gib = DEFAULT_MEMORY_GIB;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--request" | "-r" => request = Some(flag_value(args, &mut i, "--request")?.into()),
            "--output" | "-o" => output = Some(flag_value(args, &mut i, "--output")?.into()),
            "--memory-gib" => {
                memory_gib = memory_ceiling(flag_value(args, &mut i, "--memory-gib")?)?;
            }
            other => {
                return Err(argv(format!(
                    "unexpected argument {other:?}; record takes --request, --output and --memory-gib"
                )));
            }
        }
        i += 1;
    }
    let (Some(request), Some(output)) = (request, output) else {
        return Err(argv(
            "record needs --request <file> and --output <record.json>",
        ));
    };
    if request == output {
        return Err(argv("record would write its output over its request"));
    }
    let ctx = Ctx::new().with_memory_limit(memory_gib.saturating_mul(1 << 30));
    let _watcher = cancel::watch(&ctx, None)?;
    let text = read(&request)?;
    let record = guard("cli/record", || {
        replay::record::document(&ctx, &request, &text)
    })?;
    emit(&record.to_json()?, Some(&output))?;
    eprintln!(
        "qemicore: recorded {} under {} ({})",
        &record.request_hash[..8],
        record.release.identity,
        record.platform
    );
    Ok(std::process::ExitCode::SUCCESS)
}

// ───────────────────────────── replay ─────────────────────────────

/// `qemicore replay`.
pub(crate) fn cmd_replay(args: &[String]) -> std::process::ExitCode {
    finish(replay_command(args))
}

fn replay_command(args: &[String]) -> Result<std::process::ExitCode, QError> {
    const TAKES: &str = "replay takes a record or result file, or --db with --run; and \
                         --request, --across-releases and --output";
    let mut document: Option<PathBuf> = None;
    let mut db: Option<PathBuf> = None;
    let mut run: Option<String> = None;
    let mut request: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut options = Options::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--across-releases" => options.across_releases = true,
            "--db" => db = Some(flag_value(args, &mut i, "--db")?.into()),
            "--run" => run = Some(flag_value(args, &mut i, "--run")?.to_owned()),
            "--request" | "-r" => request = Some(flag_value(args, &mut i, "--request")?.into()),
            "--output" | "-o" => output = Some(flag_value(args, &mut i, "--output")?.into()),
            flag if flag.starts_with("--") => {
                return Err(argv(format!("unexpected argument {flag:?}; {TAKES}")));
            }
            path if document.is_none() => document = Some(path.into()),
            extra => return Err(argv(format!("a second document {extra:?}; {TAKES}"))),
        }
        i += 1;
    }
    let request = request.as_deref().map(read_request).transpose()?;
    // The recorded ceiling drives the run, so the context has none of its own.
    let ctx = Ctx::new();
    let _watcher = cancel::watch(&ctx, None)?;
    let report = match (document, db, run) {
        (Some(path), None, None) => {
            let text = read(&path)?;
            guard("cli/replay", || {
                replay::of_document(&ctx, &text, request.as_ref(), options)
            })?
        }
        (None, Some(db), Some(run)) => guard("cli/replay", || {
            replay::of_stored(&ctx, &db, &run, request.as_ref(), options)
        })?,
        _ => {
            return Err(argv(format!(
                "replay needs one record or result file, or --db <file.qdb> with --run <id>; {TAKES}"
            )));
        }
    };
    emit(&report.to_json()?, output.as_deref())?;
    if report.is_identical() {
        eprintln!("qemicore: {}", report.summary());
        Ok(std::process::ExitCode::SUCCESS)
    } else {
        Ok(differs("replay", report.summary()))
    }
}

// ───────────────────────────── capsule ─────────────────────────────

/// `qemicore capsule refresh | verify`.
pub(crate) fn cmd_capsule(args: &[String]) -> std::process::ExitCode {
    match args.first().map(String::as_str) {
        Some("refresh") => finish(capsule_refresh(&args[1..])),
        Some("verify") => finish(capsule_verify(&args[1..])),
        other => exit_for(&argv(format!(
            "capsule takes `refresh` or `verify`; got {}",
            other.map_or_else(|| "nothing".into(), |o| format!("{o:?}"))
        ))),
    }
}

fn capsule_refresh(args: &[String]) -> Result<std::process::ExitCode, QError> {
    let mut requests: Option<PathBuf> = None;
    let mut archive: Option<PathBuf> = None;
    let mut options = capsule::Refresh::default();
    let mut memory_gib = DEFAULT_MEMORY_GIB;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seal" => options.seal = true,
            "--replace-unsealed" => options.replace_unsealed = true,
            "--requests" => requests = Some(flag_value(args, &mut i, "--requests")?.into()),
            "--archive" => archive = Some(flag_value(args, &mut i, "--archive")?.into()),
            "--memory-gib" => {
                memory_gib = memory_ceiling(flag_value(args, &mut i, "--memory-gib")?)?;
            }
            other => {
                return Err(argv(format!(
                    "unexpected argument {other:?}; capsule refresh takes --requests, --archive, \
                     --seal, --replace-unsealed and --memory-gib"
                )));
            }
        }
        i += 1;
    }
    let (Some(requests), Some(archive)) = (requests, archive) else {
        return Err(argv(
            "capsule refresh needs --requests <dir> and --archive <dir>",
        ));
    };
    let ctx = Ctx::new().with_memory_limit(memory_gib.saturating_mul(1 << 30));
    let _watcher = cancel::watch(&ctx, None)?;
    let directory = guard("cli/capsule", || {
        capsule::refresh(&ctx, &requests, &archive, options)
    })?;
    let sample = capsule::load_sample(&directory)?;
    eprintln!(
        "qemicore: recorded {} entries{} into {}",
        sample.index.entries.len(),
        if sample.index.sealed { ", sealed," } else { "" },
        directory.display()
    );
    Ok(std::process::ExitCode::SUCCESS)
}

fn capsule_verify(args: &[String]) -> Result<std::process::ExitCode, QError> {
    let mut archive: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut require_release = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--require-release" => require_release = true,
            "--archive" => archive = Some(flag_value(args, &mut i, "--archive")?.into()),
            "--output" | "-o" => output = Some(flag_value(args, &mut i, "--output")?.into()),
            other => {
                return Err(argv(format!(
                    "unexpected argument {other:?}; capsule verify takes --archive, \
                     --require-release and --output"
                )));
            }
        }
        i += 1;
    }
    let Some(archive) = archive else {
        return Err(argv("capsule verify needs --archive <dir>"));
    };
    let ctx = Ctx::new();
    let _watcher = cancel::watch(&ctx, None)?;
    let report = guard("cli/capsule", || capsule::verify(&ctx, &archive))?;
    emit(&report.to_json()?, output.as_deref())?;
    for outcome in &report.outcomes {
        let class = if outcome.is_identical() {
            "identical"
        } else if outcome.is_binding() {
            "FAILED"
        } else {
            "finding"
        };
        eprintln!("qemicore: {class}: {}", outcome.summary());
    }
    if require_release && !report.release_sampled {
        return Err(QError::InvalidInput {
            field: "capsule".into(),
            message: format!(
                "{} holds no sample of this release ({}); record one with `qemicore capsule \
                 refresh --requests <dir> --archive {}`",
                archive.display(),
                report.running.identity,
                archive.display()
            ),
        });
    }
    let failures = report.failures();
    if failures.is_empty() {
        eprintln!(
            "qemicore: capsule verified: {} entries, {} finding(s) from other releases or platforms{}",
            report.outcomes.len(),
            report.findings().len(),
            if report.build_sampled {
                ""
            } else {
                "; no entry was this build's own, so none was bound to replay bitwise"
            }
        );
        return Ok(std::process::ExitCode::SUCCESS);
    }
    Ok(differs(
        "capsule/verify",
        format!(
            "{} archived entr{} that must replay bitwise did not: {}",
            failures.len(),
            if failures.len() == 1 { "y" } else { "ies" },
            failures
                .iter()
                .map(|o| o.path())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    ))
}

// ───────────────────────────── sbom ─────────────────────────────

/// `qemicore sbom`.
pub(crate) fn cmd_sbom(args: &[String]) -> std::process::ExitCode {
    finish(sbom_command(args))
}

fn sbom_command(args: &[String]) -> Result<std::process::ExitCode, QError> {
    let mut scope = sbom::Scope::Binary;
    let mut timestamp: Option<String> = None;
    let mut output: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--scope" => {
                scope = match flag_value(args, &mut i, "--scope")? {
                    "binary" => sbom::Scope::Binary,
                    "workspace" => sbom::Scope::Workspace,
                    other => {
                        return Err(argv(format!(
                            "--scope takes binary or workspace; got {other:?}"
                        )));
                    }
                };
            }
            "--timestamp" => timestamp = Some(flag_value(args, &mut i, "--timestamp")?.to_owned()),
            "--output" | "-o" => output = Some(flag_value(args, &mut i, "--output")?.into()),
            other => {
                return Err(argv(format!(
                    "unexpected argument {other:?}; sbom takes --scope, --timestamp and --output"
                )));
            }
        }
        i += 1;
    }
    // The reproducible-builds convention, and never the clock: with neither
    // the flag nor the variable, the document carries no time at all.
    if timestamp.is_none()
        && let Ok(epoch) = std::env::var("SOURCE_DATE_EPOCH")
    {
        let seconds = epoch.trim().parse::<u64>().map_err(|_| {
            argv(format!(
                "SOURCE_DATE_EPOCH is {epoch:?}, not a count of seconds; unset it or pass --timestamp"
            ))
        })?;
        timestamp = Some(sbom::timestamp_from_epoch(seconds));
    }
    let document = sbom::of_this_build(scope, timestamp.as_deref())?;
    emit(&document, output.as_deref())?;
    Ok(std::process::ExitCode::SUCCESS)
}

/// The lines `qemicore about` adds: the release identity and the platform.
pub(crate) fn about() {
    match replay::release::running() {
        Ok(release) => {
            println!(
                "release: {} (toolchain {}, numerical convention {}, dependencies {})",
                release.identity,
                release.toolchain,
                release.numerical_convention,
                &release.dependencies[..16]
            );
            println!("platform: {}", replay::release::platform());
        }
        Err(error) => println!("release: unavailable ({error})"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|part| (*part).to_string()).collect()
    }

    fn message(outcome: Result<std::process::ExitCode, QError>) -> String {
        outcome.expect_err("refused").to_string()
    }

    #[test]
    fn arguments_are_refused_by_name_before_anything_runs() {
        assert!(message(record(&strings(&["--request", "a.json"]))).contains("--output"));
        assert!(
            message(record(&strings(&["-r", "a.json", "-o", "a.json"])))
                .contains("over its request")
        );
        assert!(message(record(&strings(&["--bogus"]))).contains("--bogus"));
        assert!(message(record(&strings(&["--request"]))).contains("needs a value"));
        assert!(message(replay_command(&[])).contains("--db <file.qdb> with --run"));
        assert!(
            message(replay_command(&strings(&["a.json", "b.json"]))).contains("second document")
        );
        assert!(message(replay_command(&strings(&["--db", "x.qdb"]))).contains("--run"));
        assert!(
            message(replay_command(&strings(&[
                "a.json", "--db", "x.qdb", "--run", "1"
            ])))
            .contains("replay needs one")
        );
        assert!(message(replay_command(&strings(&["--verbose"]))).contains("--verbose"));
        assert!(message(capsule_refresh(&strings(&["--requests", "r"]))).contains("--archive"));
        assert!(message(capsule_refresh(&strings(&["--memory-gib", "0"]))).contains("positive"));
        assert!(message(capsule_verify(&[])).contains("--archive"));
        assert!(
            message(sbom_command(&strings(&["--scope", "everything"])))
                .contains("binary or workspace")
        );
        assert!(
            message(sbom_command(&strings(&["--timestamp", "yesterday"]))).contains("RFC 3339")
        );
    }
}
