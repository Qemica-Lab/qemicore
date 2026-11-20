use super::*;

fn submission(scheduler: Scheduler, nodes: u32, distributed: bool) -> Submission {
    Submission {
        scheduler,
        job: "/home/alice/jobs/h2o.toml".into(),
        output: "/home/alice/jobs/h2o result.json".into(),
        name: "qemicore-h2o".into(),
        nodes,
        time: Some("01:30:00".into()),
        partition: Some("short".into()),
        account: Some("chem-42".into()),
        memory_gib: Some(8),
        distributed,
        worker_port: DEFAULT_WORKER_PORT,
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
        text.contains("srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --exclude=\"$COORDINATOR\""),
        "{text}"
    );
    assert!(
        text.contains("worker --listen \"0.0.0.0:$PORT\" &"),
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
        "#PBS -l select=2:ncpus=1",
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
    for (scheduler, nodes, distributed) in [
        (Scheduler::Slurm, 1, false),
        (Scheduler::Slurm, 3, true),
        (Scheduler::Pbs, 1, false),
        (Scheduler::Pbs, 2, true),
    ] {
        let text = script(&submission(scheduler, nodes, distributed)).expect("script");
        let path = dir.join(format!("{}-{nodes}.sh", scheduler.name()));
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
