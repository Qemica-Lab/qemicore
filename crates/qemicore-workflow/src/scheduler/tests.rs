use super::*;

fn submission(scheduler: Scheduler, nodes: u32, distributed: bool) -> Submission {
    Submission {
        scheduler,
        jobs: vec![JobFile {
            job: "/home/alice/jobs/h2o.toml".into(),
            output: "/home/alice/jobs/h2o result.json".into(),
        }],
        name: "qemicore-h2o".into(),
        nodes,
        cpus: Some(16),
        time: Some("01:30:00".into()),
        partition: Some("short".into()),
        account: Some("chem-42".into()),
        memory_gib: Some(8),
        distributed,
        worker_port: Some(DEFAULT_WORKER_PORT),
        qemicore: "qemicore".into(),
    }
}

#[test]
fn a_single_node_slurm_script_runs_the_job_once() {
    let text = script(&submission(Scheduler::Slurm, 1, false)).expect("script");
    for line in [
        "#!/bin/sh",
        "#SBATCH --job-name=qemicore-h2o",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks-per-node=1",
        "#SBATCH --cpus-per-task=16",
        "#SBATCH --mem=10G",
        "RAYON_NUM_THREADS=16",
        "export RAYON_NUM_THREADS",
        "#SBATCH --time=01:30:00",
        "#SBATCH --partition=short",
        "#SBATCH --account=chem-42",
        "OUTPUT='/home/alice/jobs/h2o result.json'",
        "exec \"$QEMICORE\" run --request \"$JOB\" --output \"$OUTPUT\" --memory-gib 8",
    ] {
        assert!(
            text.lines().any(|l| l == line),
            "missing {line:?} in\n{text}"
        );
    }
    assert!(!text.contains("worker"), "{text}");
}

#[test]
fn a_distributed_slurm_script_starts_workers_on_the_other_nodes() {
    let text = script(&submission(Scheduler::Slurm, 3, true)).expect("script");
    assert!(text.contains("#SBATCH --nodes=3"), "{text}");
    assert!(
        text.contains(
            "srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --cpus-per-task=16 --exclude=\"$COORDINATOR\""
        ),
        "{text}"
    );
    assert!(
        text.contains("worker --listen \"0.0.0.0:$PORT\" --memory-gib 8 &"),
        "{text}"
    );
    assert!(
        text.contains(&format!("PORT={DEFAULT_WORKER_PORT}")),
        "{text}"
    );
    assert!(
        text.contains("--workers \"$WORKERS\" --memory-gib 8"),
        "{text}"
    );
    assert!(text.contains("export QEMICORE_DIST_TOKEN"), "{text}");
    assert!(text.contains("scontrol show hostnames"), "{text}");
}

#[test]
fn a_distributed_pbs_script_hands_the_token_over_in_a_file() {
    let text = script(&submission(Scheduler::Pbs, 2, true)).expect("script");
    for line in [
        "#PBS -N qemicore-h2o",
        "#PBS -l select=2:ncpus=16:mem=10gb",
        "#PBS -l walltime=01:30:00",
        "#PBS -q short",
        "#PBS -A chem-42",
    ] {
        assert!(
            text.lines().any(|l| l == line),
            "missing {line:?} in\n{text}"
        );
    }
    assert!(text.contains("pbsdsh -h \"$host\""), "{text}");
    assert!(text.contains("umask 077"), "{text}");
    // The token never appears on a worker's command line.
    assert!(
        text.contains("QEMICORE_DIST_TOKEN=\\$(cat '$TOKEN_FILE')"),
        "{text}"
    );
    // `pbsdsh` carries no environment: the worker's threads and ceiling are
    // on its own command line.
    assert!(
        text.contains(
            "/bin/sh -c \"RAYON_NUM_THREADS=16 QEMICORE_DIST_TOKEN=\\$(cat '$TOKEN_FILE') exec \
             '$QEMICORE' worker --listen 0.0.0.0:$PORT --memory-gib 8\" &"
        ),
        "{text}"
    );
}

#[test]
fn without_cores_slurm_takes_whole_nodes_and_pbs_is_refused() {
    let mut whole = submission(Scheduler::Slurm, 3, true);
    whole.cpus = None;
    whole.memory_gib = None;
    let text = script(&whole).expect("script");
    assert!(text.lines().any(|l| l == "#SBATCH --exclusive"), "{text}");
    assert!(!text.contains("--cpus-per-task=16"), "{text}");
    assert!(!text.contains("#SBATCH --mem"), "{text}");
    assert!(!text.contains("RAYON_NUM_THREADS"), "{text}");
    // The workers take the cores of a node, not one.
    assert!(
        text.contains("--cpus-per-task=\"$SLURM_CPUS_ON_NODE\" --exclude"),
        "{text}"
    );
    assert!(
        text.contains("worker --listen \"0.0.0.0:$PORT\" &"),
        "{text}"
    );

    let mut pbs = submission(Scheduler::Pbs, 1, false);
    pbs.cpus = None;
    let refused = script(&pbs).unwrap_err().to_string();
    assert!(refused.contains("--cpus"), "{refused}");
    let mut none = submission(Scheduler::Slurm, 1, false);
    none.cpus = Some(0);
    assert!(script(&none).is_err());
}

#[test]
fn a_torque_script_asks_in_torques_own_resource_syntax() {
    let text = script(&submission(Scheduler::Torque, 2, true)).expect("script");
    for line in [
        "#PBS -N qemicore-h2o",
        "#PBS -l nodes=2:ppn=16",
        // 10 GiB a node, and Torque counts the job's.
        "#PBS -l mem=20gb",
        "#PBS -l walltime=01:30:00",
        "#PBS -q short",
    ] {
        assert!(
            text.lines().any(|l| l == line),
            "missing {line:?} in\n{text}"
        );
    }
    assert!(!text.contains("select="), "{text}");
    assert!(!text.contains("place=scatter"), "{text}");
    assert!(text.contains("pbsdsh -h \"$host\""), "{text}");
    let mut coreless = submission(Scheduler::Torque, 1, false);
    coreless.cpus = None;
    assert!(
        script(&coreless)
            .unwrap_err()
            .to_string()
            .contains("--cpus")
    );
    assert_eq!(Scheduler::parse("torque").expect("name"), Scheduler::Torque);
    assert_eq!(Scheduler::Torque.submit_command(), "qsub");
}

#[test]
fn several_jobs_are_one_array_with_an_element_each() {
    let array = |scheduler| {
        let mut s = submission(scheduler, 1, false);
        for name in ["nh3", "it's"] {
            s.jobs.push(JobFile {
                job: format!("/home/alice/jobs/{name}.toml"),
                output: format!("/home/alice/jobs/{name}.result.json"),
            });
        }
        s
    };
    for (scheduler, directive, index) in [
        (
            Scheduler::Slurm,
            "#SBATCH --array=0-2",
            "SLURM_ARRAY_TASK_ID",
        ),
        (Scheduler::Pbs, "#PBS -J 0-2", "PBS_ARRAY_INDEX"),
        (Scheduler::Torque, "#PBS -t 0-2", "PBS_ARRAYID"),
    ] {
        let text = script(&array(scheduler)).expect("script");
        for line in [
            directive.to_owned(),
            format!("case \"${index}\" in"),
            "0) JOB='/home/alice/jobs/h2o.toml'; OUTPUT='/home/alice/jobs/h2o result.json' ;;"
                .to_owned(),
            "1) JOB='/home/alice/jobs/nh3.toml'; OUTPUT='/home/alice/jobs/nh3.result.json' ;;"
                .to_owned(),
            "2) JOB='/home/alice/jobs/it'\\''s.toml'; \
             OUTPUT='/home/alice/jobs/it'\\''s.result.json' ;;"
                .to_owned(),
            "esac".to_owned(),
            "exec \"$QEMICORE\" run --request \"$JOB\" --output \"$OUTPUT\" --memory-gib 8"
                .to_owned(),
        ] {
            assert!(
                text.lines().any(|l| l == line),
                "missing {line:?} in\n{text}"
            );
        }
    }
    // One job is no array.
    let single = script(&submission(Scheduler::Slurm, 1, false)).expect("script");
    assert!(!single.contains("--array"), "{single}");
    assert!(!single.contains("case "), "{single}");
    // A distributed job is not an element; an empty submission is nothing.
    let mut distributed = array(Scheduler::Slurm);
    distributed.distributed = true;
    distributed.nodes = 2;
    assert!(
        script(&distributed)
            .unwrap_err()
            .to_string()
            .contains("alone")
    );
    let mut empty = submission(Scheduler::Slurm, 1, false);
    empty.jobs.clear();
    assert!(script(&empty).is_err());
}

#[test]
fn an_unnamed_worker_port_is_folded_from_the_job_number() {
    let mut slurm = submission(Scheduler::Slurm, 2, true);
    slurm.worker_port = None;
    let text = script(&slurm).expect("script");
    assert!(text.contains("JOB_NUMBER=${SLURM_JOB_ID:-0}\n"), "{text}");
    assert!(
        text.contains("PORT=$((47000 + JOB_NUMBER % 1000))\n"),
        "{text}"
    );
    let mut pbs = submission(Scheduler::Pbs, 2, true);
    pbs.worker_port = None;
    let text = script(&pbs).expect("script");
    assert!(
        text.contains("JOB_NUMBER=${PBS_JOBID%%[!0-9]*}\n"),
        "{text}"
    );
    let mut zero = submission(Scheduler::Slurm, 2, true);
    zero.worker_port = Some(0);
    assert!(script(&zero).is_err());
}

/// The port arithmetic, run by a shell: the job ids the three schedulers
/// hand a script, and the port each gives.
#[test]
fn the_port_arithmetic_runs_in_a_shell() {
    let mut pbs = submission(Scheduler::Pbs, 2, true);
    pbs.worker_port = None;
    let text = script(&pbs).expect("script");
    let lines: Vec<&str> = text
        .lines()
        .filter(|l| l.starts_with("JOB_NUMBER=") || l.starts_with("PORT="))
        .collect();
    assert_eq!(lines.len(), 3, "{text}");
    for (id, port) in [
        ("1234.pbs01", "47234"),
        ("98765[7].pbs01", "47765"),
        ("", "47000"),
    ] {
        let Ok(output) = std::process::Command::new("sh")
            .arg("-c")
            .arg(format!("set -eu\n{}\necho $PORT", lines.join("\n")))
            .env("PBS_JOBID", id)
            .output()
        else {
            return;
        };
        assert_eq!(
            String::from_utf8_lossy(&output.stdout).trim(),
            port,
            "{id:?}"
        );
    }
}

#[test]
fn the_scheduler_is_asked_for_more_than_the_budget_ceiling() {
    assert_eq!(requested_memory_gib(1), 2);
    assert_eq!(requested_memory_gib(8), 10);
    assert_eq!(requested_memory_gib(64), 73);
    assert_eq!(requested_memory_gib(u64::MAX), u64::MAX);
}

#[test]
fn an_allocation_the_job_cannot_use_and_unsafe_values_are_refused() {
    let one_node = submission(Scheduler::Slurm, 1, true);
    assert!(script(&one_node).unwrap_err().to_string().contains("two"));
    let idle = submission(Scheduler::Slurm, 4, false);
    assert!(script(&idle).unwrap_err().to_string().contains("idle"));
    for bad in ["a b", "x;rm", "$(id)", ""] {
        let mut s = submission(Scheduler::Slurm, 1, false);
        s.partition = Some(bad.into());
        assert!(script(&s).is_err(), "{bad:?}");
        let mut s = submission(Scheduler::Pbs, 1, false);
        s.name = bad.into();
        assert!(script(&s).is_err(), "{bad:?}");
    }
    let mut s = submission(Scheduler::Slurm, 1, false);
    s.time = Some("1h".into());
    assert!(script(&s).is_err());
    assert_eq!(quoted("it's"), "'it'\\''s'");
}

#[test]
fn squeue_rows_are_read_back_with_their_states() {
    let rows = parse_status(Scheduler::Slurm, include_str!("fixtures/squeue.txt")).expect("rows");
    assert_eq!(rows.len(), 5);
    assert_eq!(rows[0].id, "4211");
    assert_eq!(rows[0].state, State::Running);
    assert_eq!(rows[0].nodes, Some(2));
    assert_eq!(rows[0].detail, "node[017-018]");
    assert_eq!(rows[1].state, State::Pending);
    assert_eq!(rows[1].detail, "(Priority)");
    assert_eq!(rows[2].state, State::Completing);
    assert_eq!(rows[3].state, State::Failed);
    assert_eq!(rows[4].state, State::Other);
    assert_eq!(rows[4].raw, "SPECIAL_EXIT");
    assert!(parse_status(Scheduler::Slurm, "4211|only|three\n").is_err());
}

#[test]
fn qstat_rows_are_read_back_after_the_rule() {
    let rows = parse_status(Scheduler::Pbs, include_str!("fixtures/qstat.txt")).expect("rows");
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0].id, "1001.pbs01");
    assert_eq!(rows[0].state, State::Running);
    assert_eq!(rows[0].time, "00:00:12");
    assert_eq!(rows[0].detail, "workq");
    assert_eq!(rows[1].state, State::Pending);
    assert_eq!(rows[2].state, State::Held);
    assert!(parse_status(Scheduler::Pbs, "").expect("empty").is_empty());
}

#[test]
fn the_submitted_job_id_is_read_from_either_scheduler() {
    assert_eq!(
        parse_submitted(Scheduler::Slurm, include_str!("fixtures/sbatch.txt")).expect("id"),
        "4216"
    );
    assert_eq!(
        parse_submitted(Scheduler::Pbs, include_str!("fixtures/qsub.txt")).expect("id"),
        "1004.pbs01"
    );
    assert!(parse_submitted(Scheduler::Slurm, "sbatch: error: invalid partition").is_err());
}

/// Every script parses as POSIX shell (`sh -n`), where a shell exists.
#[test]
fn every_script_is_valid_shell() {
    let dir = std::env::temp_dir().join(format!("qemicore-scheduler-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    for (scheduler, nodes, distributed, more) in [
        (Scheduler::Slurm, 1, false, 0),
        (Scheduler::Slurm, 3, true, 0),
        (Scheduler::Pbs, 1, false, 0),
        (Scheduler::Pbs, 2, true, 0),
        (Scheduler::Torque, 2, true, 0),
        (Scheduler::Slurm, 1, false, 2),
        (Scheduler::Pbs, 1, false, 2),
        (Scheduler::Torque, 1, false, 2),
    ] {
        let mut submission = submission(scheduler, nodes, distributed);
        for n in 0..more {
            submission.jobs.push(JobFile {
                job: format!("/home/alice/jobs/it's {n}.toml"),
                output: format!("/home/alice/jobs/{n}.json"),
            });
        }
        if distributed {
            submission.worker_port = None;
        }
        let text = script(&submission).expect("script");
        let path = dir.join(format!("{}-{nodes}-{more}.sh", scheduler.name()));
        std::fs::write(&path, &text).expect("write");
        let Ok(status) = std::process::Command::new("sh")
            .arg("-n")
            .arg(&path)
            .status()
        else {
            continue;
        };
        assert!(status.success(), "sh -n refused\n{text}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
