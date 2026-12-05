//! `qemicore submit` and `qemicore jobs status`: a job handed to a cluster's
//! batch scheduler, and the scheduler's queue read back
//! (`qemicore_workflow::scheduler`, which renders and parses; this file runs
//! the commands).

use std::path::{Path, PathBuf};
use std::process::Command;

use qemicore::common::QError;
use qemicore::common::schema::job::JobSpec;
use qemicore::workflow::scheduler::{
    JobFile, Scheduler, Submission, parse_status, parse_submitted, script,
};

use crate::{exit_for, flag_value};

/// The `help` lines of the two commands.
pub(crate) const USAGE: &str =
    "  qemicore submit --scheduler <slurm|pbs|torque> <job.toml|job.json>...
                 [--output <result.json>]
                 [--nodes <N>] [--cpus <N>] [--time <HH:MM:SS>]
                 [--partition <P> | --queue <Q>] [--account <A>] [--memory-gib <N>]
                 [--worker-port <port>] [--name <name>] [--qemicore <path>]
                 [--script <file.sh>] [--dry-run]
                            a batch script that runs the job (`qemicore run`) and
                            sbatch or qsub it; with engine.workers, `qemicore
                            worker` on every allocated node but the first (srun,
                            pbsdsh) and their addresses passed with `run
                            --workers`. --cpus is the cores, and threads, on
                            each node (without it Slurm asks for whole nodes;
                            PBS requires it); --memory-gib is the ceiling of
                            the run and of each worker, requested from the
                            scheduler with headroom. Several job files are
                            one array job, an element each (no --output: each
                            result goes beside its job). --worker-port
                            defaults to 47000 plus the batch job's number
                            modulo 1000. --dry-run prints the script instead
  qemicore jobs status --scheduler <slurm|pbs|torque> [--user <U>] [--from <file>] [--json]
                            the scheduler's queue (squeue, qstat) read back as
                            rows: id, name, state, time, nodes, reason or queue;
                            --from reads a saved listing instead of the command
";

fn argv(message: String) -> QError {
    QError::InvalidInput {
        field: "argv".into(),
        message,
    }
}

fn number<T: std::str::FromStr>(flag: &str, text: &str) -> Result<T, QError> {
    text.parse()
        .map_err(|_| argv(format!("{flag} wants a number, got {text:?}")))
}

fn absolute(path: &Path) -> Result<PathBuf, QError> {
    if path.is_absolute() {
        return Ok(path.to_path_buf());
    }
    let here = std::env::current_dir().map_err(|e| QError::io(".", &e))?;
    Ok(here.join(path))
}

/// A batch job's name from the job file's: letters, digits, `.`, `_`, `-`.
fn job_name(job: &Path) -> String {
    let stem = job
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("job")
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '-'
            }
        })
        .collect::<String>();
    format!("qemicore-{stem}").chars().take(64).collect()
}

struct SubmitArgs {
    scheduler: Scheduler,
    jobs: Vec<PathBuf>,
    output: Option<PathBuf>,
    nodes: Option<u32>,
    cpus: Option<u32>,
    time: Option<String>,
    partition: Option<String>,
    account: Option<String>,
    memory_gib: Option<u64>,
    worker_port: Option<u16>,
    name: Option<String>,
    qemicore: Option<String>,
    script: Option<PathBuf>,
    dry_run: bool,
}

fn parse_submit(args: &[String]) -> Result<SubmitArgs, QError> {
    let mut scheduler = None;
    let mut parsed = SubmitArgs {
        scheduler: Scheduler::Slurm,
        jobs: Vec::new(),
        output: None,
        nodes: None,
        cpus: None,
        time: None,
        partition: None,
        account: None,
        memory_gib: None,
        worker_port: None,
        name: None,
        qemicore: None,
        script: None,
        dry_run: false,
    };
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--scheduler" => scheduler = Some(Scheduler::parse(flag_value(args, &mut i, flag)?)?),
            "--request" | "-r" => parsed
                .jobs
                .push(PathBuf::from(flag_value(args, &mut i, flag)?)),
            "--output" | "-o" => {
                parsed.output = Some(PathBuf::from(flag_value(args, &mut i, flag)?));
            }
            "--nodes" => parsed.nodes = Some(number(flag, flag_value(args, &mut i, flag)?)?),
            "--cpus" => parsed.cpus = Some(number(flag, flag_value(args, &mut i, flag)?)?),
            "--time" => parsed.time = Some(flag_value(args, &mut i, flag)?.to_owned()),
            "--partition" | "--queue" => {
                parsed.partition = Some(flag_value(args, &mut i, flag)?.to_owned());
            }
            "--account" => parsed.account = Some(flag_value(args, &mut i, flag)?.to_owned()),
            "--memory-gib" => {
                parsed.memory_gib = Some(number(flag, flag_value(args, &mut i, flag)?)?);
            }
            "--worker-port" => {
                parsed.worker_port = Some(number(flag, flag_value(args, &mut i, flag)?)?);
            }
            "--name" => parsed.name = Some(flag_value(args, &mut i, flag)?.to_owned()),
            "--qemicore" => parsed.qemicore = Some(flag_value(args, &mut i, flag)?.to_owned()),
            "--script" => parsed.script = Some(PathBuf::from(flag_value(args, &mut i, flag)?)),
            "--dry-run" => parsed.dry_run = true,
            other if !other.starts_with('-') => parsed.jobs.push(PathBuf::from(other)),
            other => return Err(argv(format!("unexpected argument {other:?} to `submit`"))),
        }
        i += 1;
    }
    parsed.scheduler =
        scheduler.ok_or_else(|| argv("`submit` needs --scheduler slurm|pbs|torque".into()))?;
    if parsed.jobs.is_empty() {
        return Err(argv("`submit` needs the job file".into()));
    }
    if parsed.jobs.len() > 1 && parsed.output.is_some() {
        return Err(argv(
            "--output names one result, and an array has one per job: each is written beside \
             its job file, as <job>.result.json"
                .into(),
        ));
    }
    Ok(parsed)
}

fn submission(parsed: &SubmitArgs) -> Result<Submission, QError> {
    let utf8 = |path: &Path, flag: &str| {
        path.to_str()
            .map(str::to_owned)
            .ok_or_else(|| argv(format!("{flag}: the path is not UTF-8")))
    };
    let mut jobs = Vec::with_capacity(parsed.jobs.len());
    let mut workers = 0;
    for path in &parsed.jobs {
        let text = std::fs::read_to_string(path)
            .map_err(|e| QError::io(path.display().to_string(), &e))?;
        let spec = JobSpec::from_container(path, &text)?;
        workers = workers.max(spec.engine.workers.len());
        let job = absolute(path)?;
        let output = match &parsed.output {
            Some(output) => absolute(output)?,
            None => job.with_extension("result.json"),
        };
        jobs.push(JobFile {
            job: utf8(&job, "job")?,
            output: utf8(&output, "--output")?,
        });
    }
    let qemicore = match &parsed.qemicore {
        Some(path) => path.clone(),
        None => std::env::current_exe()
            .map_or_else(|_| "qemicore".to_owned(), |p| p.display().to_string()),
    };
    Ok(Submission {
        scheduler: parsed.scheduler,
        jobs,
        name: parsed
            .name
            .clone()
            .unwrap_or_else(|| job_name(&parsed.jobs[0])),
        // A distributed job asks for its coordinator and one node per
        // worker it names, unless told otherwise.
        nodes: parsed
            .nodes
            .unwrap_or_else(|| u32::try_from(workers + 1).unwrap_or(u32::MAX)),
        cpus: parsed.cpus,
        time: parsed.time.clone(),
        partition: parsed.partition.clone(),
        account: parsed.account.clone(),
        memory_gib: parsed.memory_gib,
        distributed: workers > 0,
        worker_port: parsed.worker_port,
        qemicore,
    })
}

pub(crate) fn cmd_submit(args: &[String]) -> std::process::ExitCode {
    let outcome = parse_submit(args).and_then(|parsed| {
        let submission = submission(&parsed)?;
        let text = script(&submission)?;
        if parsed.dry_run {
            print!("{text}");
            return Ok(());
        }
        let path = match &parsed.script {
            Some(path) => path.clone(),
            None => parsed.jobs[0].with_extension(format!("{}.sh", submission.scheduler.name())),
        };
        std::fs::write(&path, &text).map_err(|e| QError::io(path.display().to_string(), &e))?;
        let command = submission.scheduler.submit_command();
        let output =
            Command::new(command)
                .arg(&path)
                .output()
                .map_err(|e| QError::Unsupported {
                    what: format!("running {command} ({e})"),
                    hint: Some(format!(
                        "submit from a login node of the cluster, or print the script with \
                     --dry-run; it was written to {}",
                        path.display()
                    )),
                })?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        if !output.status.success() {
            return Err(QError::InvalidInput {
                field: command.into(),
                message: format!(
                    "{command} refused the script ({}): {}",
                    output.status,
                    String::from_utf8_lossy(&output.stderr).trim()
                ),
            });
        }
        let id = parse_submitted(submission.scheduler, &stdout)?;
        let mut report = serde_json::json!({
            "scheduler": submission.scheduler.name(),
            "job_id": id,
            "script": path.display().to_string(),
        });
        // One job keeps the shape it always had; an array lists its results
        // in element order.
        if let [only] = &submission.jobs[..] {
            report["output"] = only.output.as_str().into();
        } else {
            report["outputs"] = submission
                .jobs
                .iter()
                .map(|job| job.output.as_str())
                .collect();
        }
        println!("{report}");
        Ok(())
    });
    match outcome {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => exit_for(&error),
    }
}

pub(crate) fn cmd_jobs(args: &[String]) -> std::process::ExitCode {
    let outcome = (|| -> Result<(), QError> {
        if args.first().map(String::as_str) != Some("status") {
            return Err(argv("`jobs` takes one subcommand: status".into()));
        }
        let args = &args[1..];
        let mut scheduler = None;
        let mut user = None;
        let mut from = None;
        let mut json = false;
        let mut i = 0;
        while i < args.len() {
            let flag = args[i].as_str();
            match flag {
                "--scheduler" => {
                    scheduler = Some(Scheduler::parse(flag_value(args, &mut i, flag)?)?);
                }
                "--user" => user = Some(flag_value(args, &mut i, flag)?.to_owned()),
                "--from" => from = Some(PathBuf::from(flag_value(args, &mut i, flag)?)),
                "--json" => json = true,
                other => {
                    return Err(argv(format!(
                        "unexpected argument {other:?} to `jobs status`"
                    )));
                }
            }
            i += 1;
        }
        let scheduler = scheduler
            .ok_or_else(|| argv("`jobs status` needs --scheduler slurm|pbs|torque".into()))?;
        let listing = if let Some(path) = from {
            std::fs::read_to_string(&path)
                .map_err(|e| QError::io(path.display().to_string(), &e))?
        } else {
            let (command, arguments) = scheduler.status_command(user.as_deref());
            let output = Command::new(command)
                .args(&arguments)
                .output()
                .map_err(|e| QError::Unsupported {
                    what: format!("running {command} ({e})"),
                    hint: Some(
                        "run on a node of the cluster, or read a saved listing with --from".into(),
                    ),
                })?;
            if !output.status.success() {
                return Err(QError::InvalidInput {
                    field: command.into(),
                    message: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
                });
            }
            String::from_utf8_lossy(&output.stdout).into_owned()
        };
        let rows = parse_status(scheduler, &listing)?;
        if json {
            println!(
                "{}",
                serde_json::json!({"scheduler": scheduler.name(), "jobs": rows})
            );
        } else {
            for row in &rows {
                println!(
                    "{:<16} {:<24} {:<11} {:>10} {}",
                    row.id,
                    row.name,
                    serde_json::to_value(row.state)
                        .ok()
                        .and_then(|v| v.as_str().map(str::to_owned))
                        .unwrap_or_default(),
                    row.time,
                    row.detail
                );
            }
        }
        Ok(())
    })();
    match outcome {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => exit_for(&error),
    }
}
