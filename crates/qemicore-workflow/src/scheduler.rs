//! Cluster batch schedulers: a job script for Slurm, PBS Professional or
//! Torque, and the queue read back.
//!
//! `qemicore submit --scheduler slurm job.toml` writes the batch script this
//! module renders and hands it to `sbatch` (`qsub` for PBS and Torque);
//! `--dry-run` prints it instead. `qemicore jobs status --scheduler slurm` reads the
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
//! 0.0.0.0:<port>` on every other node — `srun` on Slurm, `pbsdsh` on PBS
//! and Torque — and passes their `host:port` addresses to the run with `--workers`, which
//! replaces the job's own list. The worker list is not in the job's identity
//! (the bits do not depend on who computed them), so the run id is the
//! job's wherever it ran. The session token both sides read from
//! `QEMICORE_DIST_TOKEN` is the submitter's when set and otherwise 32 bytes
//! of the first node's `/dev/urandom`, generated in the script; on PBS and
//! Torque it is handed to the workers through a file readable by the job's
//! user alone, never on a command line.
//!
//! The workers listen on `--worker-port` when it is given and otherwise on
//! [`DEFAULT_WORKER_PORT`] plus the batch job's number modulo
//! [`WORKER_PORT_SPAN`], so two distributed jobs sharing a node do not ask
//! for the same port. The run starts after a pause
//! (`QEMICORE_WORKER_STARTUP`, default 5 s) and then waits for each worker:
//! a connection a worker refuses because it is not listening yet is tried
//! again until the job's connect timeout (`engine.worker_timeouts`, 10 s by
//! default) has passed. A worker that never listens fails the run by name;
//! it is not dropped (`crate::distributed`).
//!
//! # Arrays
//!
//! Several job files in one submission are one array job: one element per
//! file, each a `qemicore run` of its own on one node, the script choosing
//! its job by the scheduler's array index (`--array=0-N` and
//! `SLURM_ARRAY_TASK_ID`; PBS Pro `-J 0-N` and `PBS_ARRAY_INDEX`; Torque `-t
//! 0-N` and `PBS_ARRAYID`). The cores, memory and wall time are those of one
//! element. A distributed job is not an array element.
//!
//! # What the script asks for
//!
//! The run is threaded, so the request is one task per node with the node's
//! cores behind it. `--cpus N` asks for `N` cores on every node (Slurm
//! `--cpus-per-task=N`, PBS `ncpus=N`) and exports `RAYON_NUM_THREADS=N`, so
//! the thread count is the request even where the scheduler does not confine
//! the job to its cores. Without `--cpus` a Slurm job asks for whole nodes
//! (`--exclusive`) and uses every core it is given, the workers taking
//! `SLURM_CPUS_ON_NODE` of the first node (the nodes of one allocation are
//! assumed alike). PBS and Torque have no whole-node request that also
//! sizes the job's cores, so a submission to either without `--cpus` is
//! refused rather than written for one core. PBS Pro is asked with `-l
//! select=N:ncpus=C:mem=M`, Torque with `-l nodes=N:ppn=C` and `-l mem=`,
//! which Torque counts over the whole job: the per-node figure times the
//! nodes.
//!
//! `--memory-gib N` is the ceiling of the run's budgeted allocations
//! (`qemicore run --memory-gib`), and of every worker's (`qemicore worker
//! --memory-gib`). The scheduler is asked for more than that per node
//! ([`requested_memory_gib`]: an eighth more, plus one), because the budget
//! counts the large arrays and not the process around them. Without the flag
//! nothing is requested: the run keeps its default ceiling and the
//! allocation the site's default memory.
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
//! - **A limit on how many array elements run at once**, and arrays of
//!   distributed jobs.
//! - **Dependencies, GPUs, accounting queries.** `jobs status` reads the
//!   queue, not the accounting database (`sacct`), so a finished job is no
//!   longer listed.
//! - **A run on a production cluster.** The Slurm script was submitted to a
//!   one-node Slurm 24.11 in a container on 2026-11-21 (a job with cores, a
//!   whole-node job, an array, a cancelled job). The PBS and Torque scripts,
//!   and any allocation of more than one node, are tested as text and as
//!   shell syntax only.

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
    /// PBS Professional (and OpenPBS): `qsub`, `pbsdsh`, `qstat`, `-l select=`.
    Pbs,
    /// Torque: the same commands, `-l nodes=N:ppn=C` and `-t` arrays.
    Torque,
}

impl Scheduler {
    /// The scheduler `name` spells: `slurm`, `pbs` or `torque`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for any other name.
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "slurm" => Ok(Self::Slurm),
            "pbs" => Ok(Self::Pbs),
            "torque" => Ok(Self::Torque),
            other => Err(QError::InvalidInput {
                field: "--scheduler".into(),
                message: format!("expected slurm, pbs or torque; got {other:?}"),
            }),
        }
    }

    /// Its spelling.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Slurm => "slurm",
            Self::Pbs => "pbs",
            Self::Torque => "torque",
        }
    }

    /// The command that submits a script.
    #[must_use]
    pub fn submit_command(self) -> &'static str {
        match self {
            Self::Slurm => "sbatch",
            Self::Pbs | Self::Torque => "qsub",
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
            Self::Pbs | Self::Torque => {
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

/// The first port a worker listens on when the submission names none.
pub const DEFAULT_WORKER_PORT: u16 = 47_000;

/// How many ports from [`DEFAULT_WORKER_PORT`] a job's number is folded
/// into, when the submission names no port.
pub const WORKER_PORT_SPAN: u16 = 1_000;

/// One job of a submission: the document and where its result goes, both
/// absolute paths on the cluster's file system.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JobFile {
    /// The job document.
    pub job: String,
    /// Where the result is written.
    pub output: String,
}

/// What a submission asks of the scheduler and of the run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Submission {
    /// Which scheduler.
    pub scheduler: Scheduler,
    /// The jobs: one is a batch job, several are one array job with an
    /// element each.
    pub jobs: Vec<JobFile>,
    /// The batch job's name.
    pub name: String,
    /// Nodes to allocate.
    pub nodes: u32,
    /// Cores on every node, and the thread count of the run and of each
    /// worker. `None` is a whole node on Slurm and refused on PBS.
    pub cpus: Option<u32>,
    /// Wall-time limit, as the scheduler spells it (`HH:MM:SS`, `D-HH:MM:SS`).
    pub time: Option<String>,
    /// Slurm partition or PBS queue.
    pub partition: Option<String>,
    /// Account charged.
    pub account: Option<String>,
    /// The memory ceiling of the run and of each worker, GiB (`qemicore run
    /// --memory-gib`). The scheduler is asked for [`requested_memory_gib`]
    /// of it per node.
    pub memory_gib: Option<u64>,
    /// Whether the job distributes its Fock builds (`engine.workers`).
    pub distributed: bool,
    /// The port each worker listens on; `None` derives it from the batch
    /// job's number ([`DEFAULT_WORKER_PORT`], [`WORKER_PORT_SPAN`]).
    pub worker_port: Option<u16>,
    /// The `qemicore` binary on the compute nodes.
    pub qemicore: String,
}

/// What the scheduler is asked for, per node, for a run whose budgeted
/// allocations stop at `ceiling_gib`: an eighth more, plus one GiB.
///
/// The budget counts the arrays a calculation reserves — integrals,
/// amplitudes, grids — and not the executable, its embedded data, thread
/// stacks or the allocator's slack. A request equal to the ceiling would have
/// the scheduler kill a run that stayed inside its own limit.
#[must_use]
pub fn requested_memory_gib(ceiling_gib: u64) -> u64 {
    ceiling_gib
        .saturating_add(ceiling_gib / 8)
        .saturating_add(1)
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
                    Scheduler::Pbs | Scheduler::Torque => "--queue",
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
        match (self.cpus, self.scheduler) {
            (Some(0), _) => return Err(invalid("--cpus", "at least one core".into())),
            (None, Scheduler::Pbs | Scheduler::Torque) => {
                return Err(invalid(
                    "--cpus",
                    "PBS and Torque size a job by the cores it names, and one that names none \
                     gets one: give the cores to use on each node"
                        .into(),
                ));
            }
            _ => {}
        }
        if self.jobs.is_empty() {
            return Err(invalid("job", "a submission needs a job file".into()));
        }
        if self.jobs.len() > 1 && self.distributed {
            return Err(invalid(
                "job",
                "a job that distributes its Fock builds (engine.workers) is submitted alone, \
                 not as an element of an array"
                    .into(),
            ));
        }
        if self.worker_port == Some(0) {
            return Err(invalid("--worker-port", "a port above zero".into()));
        }
        if self.memory_gib == Some(0) {
            return Err(invalid("--memory-gib", "at least 1".into()));
        }
        Ok(())
    }
}

/// The scheduler's directives: the allocation `s` asks for, per array
/// element when there are several jobs.
fn directives(s: &Submission, out: &mut String) {
    // The last array index; `None` for one job.
    let last = s.jobs.len().checked_sub(2).map(|n| n + 1);
    match s.scheduler {
        Scheduler::Slurm => {
            let _ = writeln!(out, "#SBATCH --job-name={}", s.name);
            if let Some(last) = last {
                let _ = writeln!(out, "#SBATCH --array=0-{last}");
            }
            let _ = writeln!(out, "#SBATCH --nodes={}", s.nodes);
            *out += "#SBATCH --ntasks-per-node=1\n";
            match s.cpus {
                Some(cpus) => {
                    let _ = writeln!(out, "#SBATCH --cpus-per-task={cpus}");
                }
                None => *out += "#SBATCH --exclusive\n",
            }
            if let Some(gib) = s.memory_gib {
                let _ = writeln!(out, "#SBATCH --mem={}G", requested_memory_gib(gib));
            }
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
        Scheduler::Pbs | Scheduler::Torque => {
            let torque = s.scheduler == Scheduler::Torque;
            let _ = writeln!(out, "#PBS -N {}", s.name);
            if let Some(last) = last {
                let flag = if torque { "-t" } else { "-J" };
                let _ = writeln!(out, "#PBS {flag} 0-{last}");
            }
            // `validate` refused a submission to either without cores.
            let cpus = s.cpus.unwrap_or(1);
            let per_node = s.memory_gib.map(requested_memory_gib);
            if torque {
                let _ = writeln!(out, "#PBS -l nodes={}:ppn={cpus}", s.nodes);
                if let Some(gib) = per_node {
                    // Torque's `mem` is the whole job's.
                    let _ = writeln!(
                        out,
                        "#PBS -l mem={}gb",
                        gib.saturating_mul(u64::from(s.nodes))
                    );
                }
            } else {
                let memory = per_node.map_or_else(String::new, |gib| format!(":mem={gib}gb"));
                let _ = writeln!(out, "#PBS -l select={}:ncpus={cpus}{memory}", s.nodes);
                *out += "#PBS -l place=scatter\n";
            }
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
}

/// `JOB` and `OUTPUT`: assigned outright for one job, chosen by the
/// scheduler's array index for several.
fn job_paths(s: &Submission, out: &mut String) {
    if let [only] = &s.jobs[..] {
        let _ = write!(
            out,
            "JOB={}\nOUTPUT={}\n",
            quoted(&only.job),
            quoted(&only.output)
        );
        return;
    }
    let index = match s.scheduler {
        Scheduler::Slurm => "SLURM_ARRAY_TASK_ID",
        Scheduler::Pbs => "PBS_ARRAY_INDEX",
        Scheduler::Torque => "PBS_ARRAYID",
    };
    *out += "# One array element per job.\n";
    let _ = writeln!(out, "case \"${index}\" in");
    for (n, file) in s.jobs.iter().enumerate() {
        let _ = writeln!(
            out,
            "{n}) JOB={}; OUTPUT={} ;;",
            quoted(&file.job),
            quoted(&file.output)
        );
    }
    let _ = writeln!(
        out,
        "*) echo \"qemicore: no job at array index ${index}\" >&2; exit 2 ;;\nesac"
    );
}

/// `PORT`: the one named, or one folded from the batch job's number.
fn worker_port(s: &Submission, out: &mut String) {
    if let Some(port) = s.worker_port {
        let _ = writeln!(out, "PORT={port}");
        return;
    }
    *out += "# A port of this job's own, so that two jobs on one node do not collide.\n";
    *out += match s.scheduler {
        Scheduler::Slurm => "JOB_NUMBER=${SLURM_JOB_ID:-0}\n",
        // `1234.server`, `1234[5].server`: the leading digits.
        Scheduler::Pbs | Scheduler::Torque => {
            "JOB_NUMBER=${PBS_JOBID%%[!0-9]*}\nJOB_NUMBER=${JOB_NUMBER:-0}\n"
        }
    };
    let _ = writeln!(
        out,
        "PORT=$(({DEFAULT_WORKER_PORT} + JOB_NUMBER % {WORKER_PORT_SPAN}))"
    );
}

/// The batch script for `submission`.
///
/// # Errors
/// As [`Submission::validate`].
pub fn script(submission: &Submission) -> Result<String> {
    submission.validate()?;
    let s = submission;
    let mut out = String::from("#!/bin/sh\n");
    directives(s, &mut out);
    let _ = write!(
        out,
        "# Written by qemicore {} (submit --scheduler {}).\nset -eu\n",
        env!("CARGO_PKG_VERSION"),
        s.scheduler.name()
    );
    let _ = writeln!(out, "QEMICORE={}", quoted(&s.qemicore));
    job_paths(s, &mut out);
    if let Some(cpus) = s.cpus {
        out += "# The thread count is the request, confined to it or not.\n";
        let _ = write!(out, "RAYON_NUM_THREADS={cpus}\nexport RAYON_NUM_THREADS\n");
    }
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
    worker_port(s, &mut out);
    match s.scheduler {
        Scheduler::Slurm => {
            out += "HOSTS=$(scontrol show hostnames \"$SLURM_JOB_NODELIST\")\n";
            out += "COORDINATOR=$(printf '%s\\n' $HOSTS | head -n 1)\n";
            out += "WORKER_HOSTS=$(printf '%s\\n' $HOSTS | tail -n +2)\n";
            // A step does not inherit the job's cores per task; without
            // this every worker would run on one.
            let cpus = s
                .cpus
                .map_or_else(|| "\"$SLURM_CPUS_ON_NODE\"".to_owned(), |n| n.to_string());
            let _ = write!(
                out,
                "srun --nodes={} --ntasks={} --ntasks-per-node=1 --cpus-per-task={cpus} --exclude=\"$COORDINATOR\" \\\n    \"$QEMICORE\" worker --listen \"0.0.0.0:$PORT\"{memory} &\n",
                s.nodes - 1,
                s.nodes - 1
            );
        }
        Scheduler::Pbs | Scheduler::Torque => {
            out += "cd \"${PBS_O_WORKDIR:-.}\"\n";
            out += "HOSTS=$(sort -u \"$PBS_NODEFILE\")\n";
            out += "COORDINATOR=$(printf '%s\\n' $HOSTS | head -n 1)\n";
            out += "WORKER_HOSTS=$(printf '%s\\n' $HOSTS | tail -n +2)\n";
            out += "# The token reaches the workers through a file only this user reads.\n";
            out += "TOKEN_FILE=\"$PWD/.qemicore-token.$PBS_JOBID\"\n";
            out += "(umask 077; printf '%s' \"$QEMICORE_DIST_TOKEN\" > \"$TOKEN_FILE\")\n";
            out += "trap 'rm -f \"$TOKEN_FILE\"' EXIT\n";
            out += "for host in $WORKER_HOSTS; do\n";
            // `pbsdsh` starts the worker without this script's environment.
            let threads = s
                .cpus
                .map_or_else(String::new, |n| format!("RAYON_NUM_THREADS={n} "));
            let _ = writeln!(
                out,
                "    pbsdsh -h \"$host\" -- /bin/sh -c \"{threads}QEMICORE_DIST_TOKEN=\\$(cat '$TOKEN_FILE') exec '$QEMICORE' worker --listen 0.0.0.0:$PORT{memory}\" &"
            );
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
        Scheduler::Pbs | Scheduler::Torque => text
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
/// [`SQUEUE_FORMAT`] for Slurm, `qstat`'s default table for PBS and Torque.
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
        Scheduler::Pbs | Scheduler::Torque => {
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
        "schedulers": ["slurm", "pbs", "torque"],
        "submit": "qemicore submit --scheduler slurm|pbs|torque <job>... [--output] [--nodes] [--cpus] [--time] \
                   [--partition|--queue] [--account] [--memory-gib] [--worker-port] [--name] \
                   [--script] [--dry-run]: a batch script running `qemicore run`; with \
                   engine.workers, `qemicore worker` on every node but the first (srun, pbsdsh) \
                   and their addresses passed with `run --workers`; several job files are \
                   one array job",
        "status": format!("qemicore jobs status --scheduler slurm|pbs|torque [--user] [--from <file>] \
                   [--json]: squeue --format={SQUEUE_FORMAT} or qstat, read back as rows"),
        "pbs_resources": "pbs writes PBS Pro's `-l select=N:ncpus=C:mem=M`; torque writes \
                          `-l nodes=N:ppn=C` and the whole job's `-l mem=`",
        "array": "several job files: --array=0-N (Slurm), -J 0-N (PBS Pro), -t 0-N (Torque), \
                  one `qemicore run` per element; no limit on concurrent elements, no \
                  distributed elements",
        "worker_port": format!("--worker-port, else {DEFAULT_WORKER_PORT} + the batch job's \
                  number modulo {WORKER_PORT_SPAN}"),
        "resources": "one task per node; --cpus N is the cores per node and RAYON_NUM_THREADS \
                      (without it Slurm asks for whole nodes, --exclusive, and PBS is refused); \
                      --memory-gib N is the ceiling of the run and of each worker, and the \
                      scheduler is asked for N + N/8 + 1 GiB per node",
        "worker_startup": "a pause, QEMICORE_WORKER_STARTUP seconds (default 5), then each \
                           worker is tried until the job's connect timeout; one that never \
                           listens fails the run",
    })
}

#[cfg(test)]
mod tests;
