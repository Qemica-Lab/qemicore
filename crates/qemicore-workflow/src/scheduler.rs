//! Cluster batch schedulers: a job script for Slurm or PBS, and the queue
//! read back.
//!
//! `qemicore submit --scheduler slurm job.toml` writes the batch script this
//! module renders and hands it to `sbatch` (`qsub` for PBS); `--dry-run`
//! prints it instead. `qemicore jobs status --scheduler slurm` reads the
//! scheduler's own queue listing (`squeue`, `qstat`) back as typed rows.
//! Nothing here talks to a scheduler: [`script`] is text from a
//! [`Submission`], [`parse_submitted`] and [`parse_status`] are text to
//! values, and the CLI runs the commands. That keeps every piece testable on
//! fixtures, with no cluster.
//!
//! # What the script runs
//!
//! One `qemicore run` of the job on the first allocated node, writing the
//! result file the submission names. A job with `engine.workers` (a
//! distributed Fock build, `crate::distributed`) is run across the
//! allocation: the script starts one `qemicore worker --listen
//! 0.0.0.0:<port>` on every other node — `srun` on Slurm, `pbsdsh` on PBS —
//! and passes their `host:port` addresses to the run with `--workers`, which
//! replaces the job's own list. The worker list is not in the job's identity
//! (the bits do not depend on who computed them), so the run id is the
//! job's wherever it ran. The session token both sides read from
//! `QEMICORE_DIST_TOKEN` is the submitter's when set and otherwise 32 bytes
//! of the first node's `/dev/urandom`, generated in the script; on PBS it is
//! handed to the workers through a file readable by the job's user alone,
//! never on a command line.
//!
//! # Validation
//!
//! Every value the script interpolates is checked before it is written:
//! the job name, partition (queue) and account are `[A-Za-z0-9._-]`, the
//! wall time is digits, `:` and `-`, paths are single-quoted with any quote
//! escaped. A distributed job needs at least two nodes (the coordinator and
//! one worker), and a job without workers is refused more than one: an
//! allocation the run cannot use is refused rather than paid for.
//!
//! # What is not here
//!
//! - **Torque's resource syntax.** The PBS script asks for nodes with PBS
//!   Pro's `-l select=N`; Torque's `-l nodes=N` is not written.
//! - **Waiting for the workers.** The run starts after a fixed pause
//!   (`QEMICORE_WORKER_STARTUP`, default 5 s); a worker that is not yet
//!   listening when the coordinator connects is dropped and its tiles are
//!   computed locally — the same bits, later (`crate::distributed`).
//! - **Arrays, dependencies, GPUs, accounting queries.** One job per
//!   submission; `jobs status` reads the queue, not the accounting database
//!   (`sacct`), so a finished job is no longer listed.

use std::fmt::Write as _;

use qemicore_common::{QError, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// A batch scheduler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Scheduler {
    /// Slurm: `sbatch`, `srun`, `squeue`.
    Slurm,
    /// PBS Professional: `qsub`, `pbsdsh`, `qstat`.
    Pbs,
}

impl Scheduler {
    /// The scheduler `name` spells: `slurm` or `pbs`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for any other name.
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "slurm" => Ok(Self::Slurm),
            "pbs" => Ok(Self::Pbs),
            other => Err(QError::InvalidInput {
                field: "--scheduler".into(),
                message: format!("expected slurm or pbs; got {other:?}"),
            }),
        }
    }

    /// Its spelling.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Slurm => "slurm",
            Self::Pbs => "pbs",
        }
    }

    /// The command that submits a script.
    #[must_use]
    pub fn submit_command(self) -> &'static str {
        match self {
            Self::Slurm => "sbatch",
            Self::Pbs => "qsub",
        }
    }

    /// The command and arguments that list the queue in the form
    /// [`parse_status`] reads, for `user` when given.
    #[must_use]
    pub fn status_command(self, user: Option<&str>) -> (&'static str, Vec<String>) {
        match self {
            Self::Slurm => {
                let mut args = vec!["--noheader".to_owned(), format!("--format={SQUEUE_FORMAT}")];
                if let Some(user) = user {
                    args.push(format!("--user={user}"));
                }
                ("squeue", args)
            }
            Self::Pbs => {
                let mut args = Vec::new();
                if let Some(user) = user {
                    args.push("-u".to_owned());
                    args.push(user.to_owned());
                }
                ("qstat", args)
            }
        }
    }
}

/// The `squeue --format` [`parse_status`] reads: id, name, state, elapsed
/// time, node count and reason or node list, `|`-separated.
pub const SQUEUE_FORMAT: &str = "%i|%j|%T|%M|%D|%R";

/// The default port a worker listens on.
pub const DEFAULT_WORKER_PORT: u16 = 47_000;

/// What a submission asks of the scheduler and of the run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Submission {
    /// Which scheduler.
    pub scheduler: Scheduler,
    /// The job document, as an absolute path on the cluster's file system.
    pub job: String,
    /// Where the result is written, likewise.
    pub output: String,
    /// The batch job's name.
    pub name: String,
    /// Nodes to allocate.
    pub nodes: u32,
    /// Wall-time limit, as the scheduler spells it (`HH:MM:SS`, `D-HH:MM:SS`).
    pub time: Option<String>,
    /// Slurm partition or PBS queue.
    pub partition: Option<String>,
    /// Account charged.
    pub account: Option<String>,
    /// The run's memory ceiling, GiB (`qemicore run --memory-gib`).
    pub memory_gib: Option<u64>,
    /// Whether the job distributes its Fock builds (`engine.workers`).
    pub distributed: bool,
    /// The port each worker listens on.
    pub worker_port: u16,
    /// The `qemicore` binary on the compute nodes.
    pub qemicore: String,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn plain(field: &str, value: &str) -> Result<()> {
    let ok = !value.is_empty()
        && value.len() <= 64
        && value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'));
    if ok {
        Ok(())
    } else {
        Err(invalid(
            field,
            format!("{value:?}: letters, digits, '.', '_' and '-' only, at most 64"),
        ))
    }
}

/// `text` single-quoted for a POSIX shell.
#[must_use]
pub fn quoted(text: &str) -> String {
    format!("'{}'", text.replace('\'', "'\\''"))
}

impl Submission {
    /// Check every value the script interpolates, and the allocation
    /// against the job.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] naming the flag.
    pub fn validate(&self) -> Result<()> {
        plain("--name", &self.name)?;
        if let Some(partition) = &self.partition {
            plain(
                match self.scheduler {
                    Scheduler::Slurm => "--partition",
                    Scheduler::Pbs => "--queue",
                },
                partition,
            )?;
        }
        if let Some(account) = &self.account {
            plain("--account", account)?;
        }
        if let Some(time) = &self.time {
            let ok = !time.is_empty()
                && time.len() <= 16
                && time.starts_with(|c: char| c.is_ascii_digit())
                && time
                    .chars()
                    .all(|c| c.is_ascii_digit() || c == ':' || c == '-');
            if !ok {
                return Err(invalid(
                    "--time",
                    format!("{time:?}: a wall time such as 01:30:00 or 2-00:00:00"),
                ));
            }
        }
        if self.nodes == 0 {
            return Err(invalid("--nodes", "at least one node".into()));
        }
        if self.distributed && self.nodes < 2 {
            return Err(invalid(
                "--nodes",
                "the job distributes its Fock builds (engine.workers) and needs at least two \
                 nodes: the coordinator and one worker"
                    .into(),
            ));
        }
        if !self.distributed && self.nodes > 1 {
            return Err(invalid(
                "--nodes",
                format!(
                    "the job runs on one node (it names no engine.workers); {} nodes would be \
                     allocated and idle",
                    self.nodes
                ),
            ));
        }
        if self.worker_port == 0 {
            return Err(invalid("--worker-port", "a port above zero".into()));
        }
        if self.memory_gib == Some(0) {
            return Err(invalid("--memory-gib", "at least 1".into()));
        }
        Ok(())
    }
}

/// The batch script for `submission`.
///
/// # Errors
/// As [`Submission::validate`].
pub fn script(submission: &Submission) -> Result<String> {
    submission.validate()?;
    let s = submission;
    let mut out = String::from("#!/bin/sh\n");
    match s.scheduler {
        Scheduler::Slurm => {
            let _ = writeln!(out, "#SBATCH --job-name={}", s.name);
            let _ = writeln!(out, "#SBATCH --nodes={}", s.nodes);
            out += "#SBATCH --ntasks-per-node=1\n";
            if let Some(time) = &s.time {
                let _ = writeln!(out, "#SBATCH --time={time}");
            }
            if let Some(partition) = &s.partition {
                let _ = writeln!(out, "#SBATCH --partition={partition}");
            }
            if let Some(account) = &s.account {
                let _ = writeln!(out, "#SBATCH --account={account}");
            }
        }
        Scheduler::Pbs => {
            let _ = writeln!(out, "#PBS -N {}", s.name);
            let _ = writeln!(out, "#PBS -l select={}:ncpus=1", s.nodes);
            out += "#PBS -l place=scatter\n";
            if let Some(time) = &s.time {
                let _ = writeln!(out, "#PBS -l walltime={time}");
            }
            if let Some(queue) = &s.partition {
                let _ = writeln!(out, "#PBS -q {queue}");
            }
            if let Some(account) = &s.account {
                let _ = writeln!(out, "#PBS -A {account}");
            }
        }
    }
    let _ = write!(
        out,
        "# Written by qemicore {} (submit --scheduler {}).\nset -eu\n",
        env!("CARGO_PKG_VERSION"),
        s.scheduler.name()
    );
    let _ = writeln!(out, "QEMICORE={}", quoted(&s.qemicore));
    let _ = write!(
        out,
        "JOB={}\nOUTPUT={}\n",
        quoted(&s.job),
        quoted(&s.output)
    );
    let memory = s
        .memory_gib
        .map_or_else(String::new, |gib| format!(" --memory-gib {gib}"));
    if !s.distributed {
        let _ = writeln!(
            out,
            "exec \"$QEMICORE\" run --request \"$JOB\" --output \"$OUTPUT\"{memory}"
        );
        return Ok(out);
    }
    out += "# One session token for the coordinator and its workers.\n";
    out += "QEMICORE_DIST_TOKEN=\"${QEMICORE_DIST_TOKEN:-$(od -An -N32 -tx1 /dev/urandom | tr -d ' \\n')}\"\nexport QEMICORE_DIST_TOKEN\n";
    let _ = writeln!(out, "PORT={}", s.worker_port);
    match s.scheduler {
        Scheduler::Slurm => {
            out += "HOSTS=$(scontrol show hostnames \"$SLURM_JOB_NODELIST\")\n";
            out += "COORDINATOR=$(printf '%s\\n' $HOSTS | head -n 1)\n";
            out += "WORKER_HOSTS=$(printf '%s\\n' $HOSTS | tail -n +2)\n";
            let _ = write!(
                out,
                "srun --nodes={} --ntasks={} --ntasks-per-node=1 --exclude=\"$COORDINATOR\" \\\n    \"$QEMICORE\" worker --listen \"0.0.0.0:$PORT\" &\n",
                s.nodes - 1,
                s.nodes - 1
            );
        }
        Scheduler::Pbs => {
            out += "cd \"${PBS_O_WORKDIR:-.}\"\n";
            out += "HOSTS=$(sort -u \"$PBS_NODEFILE\")\n";
            out += "COORDINATOR=$(printf '%s\\n' $HOSTS | head -n 1)\n";
            out += "WORKER_HOSTS=$(printf '%s\\n' $HOSTS | tail -n +2)\n";
            out += "# The token reaches the workers through a file only this user reads.\n";
            out += "TOKEN_FILE=\"$PWD/.qemicore-token.$PBS_JOBID\"\n";
            out += "(umask 077; printf '%s' \"$QEMICORE_DIST_TOKEN\" > \"$TOKEN_FILE\")\n";
            out += "trap 'rm -f \"$TOKEN_FILE\"' EXIT\n";
            out += "for host in $WORKER_HOSTS; do\n";
            out += "    pbsdsh -h \"$host\" -- /bin/sh -c \"QEMICORE_DIST_TOKEN=\\$(cat '$TOKEN_FILE') exec '$QEMICORE' worker --listen 0.0.0.0:$PORT\" &\n";
            out += "done\n";
        }
    }
    out += "WORKERS=$(printf '%s\\n' $WORKER_HOSTS | sed \"s/\\$/:$PORT/\" | paste -sd, -)\n";
    out += "sleep \"${QEMICORE_WORKER_STARTUP:-5}\"\n";
    let _ = write!(
        out,
        "if \"$QEMICORE\" run --request \"$JOB\" --output \"$OUTPUT\" --workers \"$WORKERS\"{memory}; then\n    STATUS=0\nelse\n    STATUS=$?\nfi\n"
    );
    out += "# The workers serve until their allocation ends; stop them now.\n";
    out += "kill $(jobs -p) 2>/dev/null || true\nexit $STATUS\n";
    Ok(out)
}

/// The batch job id in what `sbatch` or `qsub` printed.
///
/// # Errors
/// [`QError::InvalidInput`] when the text carries no id.
pub fn parse_submitted(scheduler: Scheduler, text: &str) -> Result<String> {
    let found = match scheduler {
        Scheduler::Slurm => text.lines().find_map(|line| {
            line.trim()
                .strip_prefix("Submitted batch job ")
                .map(|rest| rest.split_whitespace().next().unwrap_or("").to_owned())
        }),
        Scheduler::Pbs => text
            .lines()
            .map(str::trim)
            .find(|line| !line.is_empty() && !line.contains(char::is_whitespace))
            .map(str::to_owned),
    };
    found.filter(|id| !id.is_empty()).ok_or_else(|| {
        invalid(
            scheduler.submit_command(),
            format!("no job id in the scheduler's answer: {:?}", text.trim()),
        )
    })
}

/// A batch job's state, the schedulers' spellings brought to one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    /// Waiting for an allocation.
    Pending,
    /// Running.
    Running,
    /// Finishing.
    Completing,
    /// Finished.
    Completed,
    /// Failed, timed out, ran out of memory or lost its node.
    Failed,
    /// Cancelled.
    Cancelled,
    /// Held or suspended.
    Held,
    /// Anything else the scheduler reports; `raw` says what.
    Other,
}

/// One job of a queue listing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobStatus {
    /// The scheduler's job id.
    pub id: String,
    /// The job's name.
    pub name: String,
    /// The state.
    pub state: State,
    /// The state as the scheduler spelled it.
    pub raw: String,
    /// Elapsed or used time, as the scheduler spelled it.
    pub time: String,
    /// Nodes, where the listing gives them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nodes: Option<u32>,
    /// The pending reason or node list (Slurm), or the queue (PBS).
    pub detail: String,
}

fn slurm_state(raw: &str) -> State {
    match raw {
        "PENDING" | "CONFIGURING" | "REQUEUED" => State::Pending,
        "RUNNING" => State::Running,
        "COMPLETING" | "STAGE_OUT" => State::Completing,
        "COMPLETED" => State::Completed,
        "FAILED" | "TIMEOUT" | "OUT_OF_MEMORY" | "NODE_FAIL" | "BOOT_FAIL" | "DEADLINE"
        | "PREEMPTED" => State::Failed,
        "CANCELLED" => State::Cancelled,
        "SUSPENDED" | "STOPPED" | "RESV_DEL_HOLD" | "REQUEUE_HOLD" => State::Held,
        _ => State::Other,
    }
}

fn pbs_state(raw: &str) -> State {
    match raw {
        "Q" | "W" | "T" => State::Pending,
        "R" | "B" => State::Running,
        "E" => State::Completing,
        "F" | "C" | "X" => State::Completed,
        "H" | "S" | "U" => State::Held,
        _ => State::Other,
    }
}

/// The jobs in a queue listing: `squeue --noheader --format=`
/// [`SQUEUE_FORMAT`] for Slurm, `qstat`'s default table for PBS.
///
/// # Errors
/// [`QError::InvalidInput`] naming the line that is not a row of the
/// listing.
pub fn parse_status(scheduler: Scheduler, text: &str) -> Result<Vec<JobStatus>> {
    let bad = |n: usize, line: &str| {
        invalid(
            scheduler.status_command(None).0,
            format!("line {}: not a row of the listing: {line:?}", n + 1),
        )
    };
    let mut out = Vec::new();
    match scheduler {
        Scheduler::Slurm => {
            for (n, line) in text.lines().enumerate() {
                if line.trim().is_empty() {
                    continue;
                }
                let fields: Vec<&str> = line.splitn(6, '|').collect();
                let [id, name, state, time, nodes, detail] = fields[..] else {
                    return Err(bad(n, line));
                };
                out.push(JobStatus {
                    id: id.trim().to_owned(),
                    name: name.trim().to_owned(),
                    state: slurm_state(state.trim()),
                    raw: state.trim().to_owned(),
                    time: time.trim().to_owned(),
                    nodes: Some(nodes.trim().parse().map_err(|_| bad(n, line))?),
                    detail: detail.trim().to_owned(),
                });
            }
        }
        Scheduler::Pbs => {
            let mut past_rule = false;
            for (n, line) in text.lines().enumerate() {
                if !past_rule {
                    past_rule = line.trim_start().starts_with("---");
                    continue;
                }
                if line.trim().is_empty() {
                    continue;
                }
                let fields: Vec<&str> = line.split_whitespace().collect();
                let [id, name, _user, time, state, queue] = fields[..] else {
                    return Err(bad(n, line));
                };
                out.push(JobStatus {
                    id: id.to_owned(),
                    name: name.to_owned(),
                    state: pbs_state(state),
                    raw: state.to_owned(),
                    time: time.to_owned(),
                    nodes: None,
                    detail: queue.to_owned(),
                });
            }
        }
    }
    Ok(out)
}

/// The capability document's account of the scheduler adapters.
#[must_use]
pub fn capabilities() -> Value {
    json!({
        "schedulers": ["slurm", "pbs"],
        "submit": "qemicore submit --scheduler slurm|pbs <job> [--output] [--nodes] [--time] \
                   [--partition|--queue] [--account] [--memory-gib] [--worker-port] [--name] \
                   [--script] [--dry-run]: a batch script running `qemicore run`; with \
                   engine.workers, `qemicore worker` on every node but the first (srun, pbsdsh) \
                   and their addresses passed with `run --workers`",
        "status": format!("qemicore jobs status --scheduler slurm|pbs [--user] [--from <file>] \
                   [--json]: squeue --format={SQUEUE_FORMAT} or qstat, read back as rows"),
        "pbs_resources": "PBS Pro `-l select=N`; Torque's `-l nodes=N` is not written",
        "worker_startup": "a fixed pause, QEMICORE_WORKER_STARTUP seconds (default 5)",
    })
}

#[cfg(test)]
mod tests;
