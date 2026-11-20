//! Campaign memoization through the actual CLI, with no optional binary skip.
use qemicore::{
    common::{
        QError,
        ctx::Ctx,
        schema::{job::JobSpec, result::CalcResult},
    },
    workflow::{
        container::sqlite::{Campaign, JobStatus},
        store::{CacheKey, ResultStore, SqliteStore},
    },
};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
};

fn root(label: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "qemicore-campaign-store-{label}-{}",
        std::process::id()
    ));
    fs::create_dir(&root).unwrap();
    root
}

fn job(intent: &str) -> JobSpec {
    JobSpec::from_json(
        &serde_json::json!({
            "mol":{"geom":"H 0 0 0\nH 0 0 0.74"},
            "method":{"method":"RHF","basis":"STO-3G"},
            "engine":{"stability":{"mode":"off"}},
            "task":{"intent":intent,"experiment":intent}
        })
        .to_string(),
    )
    .unwrap()
}

fn command(root: &Path, threads: &str) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_qemicore"));
    cmd.current_dir(root)
        .env_clear()
        .env("PATH", "")
        .env("RAYON_NUM_THREADS", threads);
    cmd
}

fn campaign(root: &Path, threads: &str, memory: &str) -> Output {
    command(root, threads)
        .args(["campaign", "--db", "campaign.qdb", "--memory-gib", memory])
        .output()
        .unwrap()
}

fn run(root: &Path, request: &JobSpec, threads: &str, memory: &str) -> CalcResult {
    fs::write(root.join("request.json"), request.to_json().unwrap()).unwrap();
    let done = command(root, threads)
        .args([
            "run",
            "--request",
            "request.json",
            "--output",
            "result.json",
            "--store",
            "campaign.qdb",
            "--memory-gib",
            memory,
        ])
        .output()
        .unwrap();
    assert!(done.status.success(), "{done:?}");
    CalcResult::from_json(&fs::read_to_string(root.join("result.json")).unwrap()).unwrap()
}

fn scientific(result: &CalcResult) -> Vec<u8> {
    let mut value = serde_json::to_value(result).unwrap();
    let run = value["run"].as_object_mut().unwrap();
    for field in ["cached", "wall_seconds", "intent", "experiment"] {
        run.remove(field);
    }
    // JSON value equality alone merges +0.0 and -0.0. Round-trip bytes retain
    // finite float bits; schema nulls do not encode arbitrary NaN payload bits.
    serde_json::to_vec(&value).unwrap()
}

#[test]
fn ordinary_store_paths_preserve_the_database_and_live_sidecars() {
    let root = root("path-safety");
    let request = root.join("request.json");
    fs::write(&request, job("paths").to_json().unwrap()).unwrap();
    let db = root.join("campaign.qdb");
    let campaign = Campaign::open(&db).unwrap();
    campaign.add(&job("retained")).unwrap();
    fs::write(root.join("result.json"), "retain result").unwrap();
    fs::write(root.join("report.md"), "retain report").unwrap();
    let snapshot = || path_safety_snapshot(&root);
    let before = snapshot();
    for suffix in ["", "-wal", "-shm", "-journal"] {
        let target = format!("campaign.qdb{suffix}");
        for flag in ["--request", "--output", "--report", "--molden"] {
            let done = command(&root, "2")
                .args([
                    "run",
                    "--request",
                    "request.json",
                    "--output",
                    "result.json",
                    "--report",
                    "report.md",
                    "--store",
                    "campaign.qdb",
                    flag,
                    &target,
                ])
                .output()
                .unwrap();
            assert!(!done.status.success(), "{flag} {target}: {done:?}");
            assert!(
                String::from_utf8_lossy(&done.stderr).contains("aliases"),
                "{done:?}"
            );
            assert_eq!(snapshot(), before);
        }
    }
    // Refuse stale .part aliases before cleanup, even for a non-database file.
    for (output_flag, target) in [("--output", "result.json"), ("--report", "report.md")] {
        let store = format!("{target}.part");
        fs::write(root.join(&store), "retain temporary/database").unwrap();
        let done = command(&root, "2")
            .args([
                "run",
                "--request",
                "request.json",
                "--output",
                "result.json",
                "--store",
                &store,
                output_flag,
                target,
            ])
            .output()
            .unwrap();
        assert!(!done.status.success(), "{done:?}");
        assert_eq!(
            fs::read_to_string(root.join(&store)).unwrap(),
            "retain temporary/database"
        );
        assert_eq!(snapshot(), before);
        fs::remove_file(root.join(store)).unwrap();
    }
    #[cfg(unix)]
    {
        for name in ["symbolic.json", "hard.json"] {
            let alias = root.join(name);
            if name == "symbolic.json" {
                std::os::unix::fs::symlink(&db, &alias).unwrap();
            } else {
                fs::hard_link(&db, &alias).unwrap();
            }
            let done = command(&root, "2")
                .args([
                    "run",
                    "--request",
                    "request.json",
                    "--output",
                    name,
                    "--store",
                    "campaign.qdb",
                ])
                .output()
                .unwrap();
            assert!(!done.status.success(), "{done:?}");
            assert_eq!(snapshot(), before);
            fs::remove_file(alias).unwrap();
        }
    }
    drop(campaign);
    for name in ["campaign.qdb", "request.json", "result.json", "report.md"] {
        fs::remove_file(root.join(name)).unwrap();
    }
    fs::remove_dir(root).unwrap();
}

fn path_safety_snapshot(root: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    [
        "campaign.qdb",
        "campaign.qdb-wal",
        "campaign.qdb-shm",
        "request.json",
        "result.json",
        "report.md",
    ]
    .into_iter()
    .map(|name| {
        let path = root.join(name);
        let bytes = fs::read(&path).unwrap();
        (path, bytes)
    })
    .collect()
}

#[test]
fn cube_export_cannot_overwrite_a_store_even_when_exports_bypass_caching() {
    let root = root("cube-path-safety");
    let db = root.join("density.cube");
    let campaign = Campaign::open(&db).unwrap();
    campaign.add(&job("retained")).unwrap();
    let snapshot = || {
        ["density.cube", "density.cube-wal", "density.cube-shm"]
            .map(|name| fs::read(root.join(name)).unwrap())
    };
    let before = snapshot();
    let mut request = job("cube");
    request.task.cubes = vec!["density".into()];
    fs::write(root.join("request.json"), request.to_json().unwrap()).unwrap();
    let done = command(&root, "2")
        .args([
            "run",
            "--request",
            "request.json",
            "--output",
            "result.json",
            "--store",
            "density.cube",
            "--cube-dir",
            ".",
        ])
        .output()
        .unwrap();
    assert!(!done.status.success(), "{done:?}");
    let result =
        CalcResult::from_json(&fs::read_to_string(root.join("result.json")).unwrap()).unwrap();
    assert!(result.error.unwrap().to_string().contains("aliases"));
    assert_eq!(snapshot(), before);
    drop(campaign);
    for name in ["density.cube", "request.json", "result.json"] {
        fs::remove_file(root.join(name)).unwrap();
    }
    fs::remove_dir(root).unwrap();
}

#[test]
fn scientific_bytes_preserve_signed_zero_and_ignore_only_invocation_metadata() {
    let mut first = CalcResult::failed(
        qemicore::workflow::run_info(&Ctx::new(), "comparison-fixture", 0.0),
        String::new(),
        QError::InvalidInput {
            field: "test".into(),
            message: "comparison fixture".into(),
        },
    );
    first.energy.total = 0.0;
    let mut second = first.clone();
    second.run.cached = true;
    second.run.wall_seconds = 1.0;
    second.run.intent = Some("current intent".into());
    second.run.experiment = Some("current experiment".into());
    assert_eq!(scientific(&first), scientific(&second));
    second.energy.total = -0.0;
    assert_ne!(scientific(&first), scientific(&second));
    second.energy.total = f64::from_bits(1);
    assert_ne!(scientific(&first), scientific(&second));
}

fn cleanup(root: &Path) {
    // All database/reader handles are dropped by callers before cleanup.
    for entry in fs::read_dir(root).unwrap() {
        fs::remove_file(entry.unwrap().path()).unwrap();
    }
    fs::remove_dir(root).unwrap();
}

#[test]
fn duplicate_campaign_rows_share_calculations_but_preserve_current_provenance() {
    let mut reference = None;
    for threads in ["1", "2", "8"] {
        let root = root(&format!("duplicates-{threads}"));
        let path = root.join("campaign.qdb");
        let (first_id, second_id) = {
            let queue = Campaign::open(&path).unwrap();
            (
                queue.add(&job("first")).unwrap(),
                queue.add(&job("second")).unwrap(),
            )
        };
        assert_ne!(first_id, second_id);
        let done = campaign(&root, threads, "1");
        assert!(done.status.success(), "{done:?}");
        let before = {
            let queue = Campaign::open(&path).unwrap();
            assert_eq!(queue.count(JobStatus::Done).unwrap(), 2);
            assert_eq!(queue.count(JobStatus::Pending).unwrap(), 0);
            let first = queue.result(first_id).unwrap().unwrap();
            let second = queue.result(second_id).unwrap().unwrap();
            assert!(!first.run.cached);
            assert!(second.run.cached);
            assert_eq!(second.run.intent.as_deref(), Some("second"));
            assert_eq!(second.run.experiment.as_deref(), Some("second"));
            assert_eq!(scientific(&first), scientific(&second));
            let current = scientific(&first);
            if let Some(expected) = &reference {
                assert_eq!(&current, expected, "fresh campaign at {threads} threads");
            } else {
                reference = Some(current);
            }
            (first.to_json().unwrap(), second.to_json().unwrap())
        };
        let replay = run(&root, &job("single run"), threads, "1");
        assert!(replay.run.cached);
        assert_eq!(replay.run.intent.as_deref(), Some("single run"));
        assert_eq!(SqliteStore::open(&path).unwrap().len().unwrap(), 1);
        let done = campaign(&root, threads, "1");
        assert!(done.status.success(), "{done:?}");
        {
            let queue = Campaign::open(&path).unwrap();
            assert_eq!(
                queue.result(first_id).unwrap().unwrap().to_json().unwrap(),
                before.0
            );
            assert_eq!(
                queue.result(second_id).unwrap().unwrap().to_json().unwrap(),
                before.1
            );
        }
        cleanup(&root);
    }
}

#[test]
fn campaign_reuses_single_run_cache_only_for_a_compatible_memory_profile() {
    for memory in ["1", "2"] {
        let root = root(&format!("profile-{memory}"));
        let path = root.join("campaign.qdb");
        let initial = run(&root, &job("seed"), "1", "1");
        assert!(!initial.run.cached);
        let id = Campaign::open(&path)
            .unwrap()
            .add(&job("campaign"))
            .unwrap();
        let done = campaign(&root, "8", memory);
        assert!(done.status.success(), "{done:?}");
        {
            let queue = Campaign::open(&path).unwrap();
            let result = queue.result(id).unwrap().unwrap();
            assert_eq!(result.run.cached, memory == "1");
            assert_eq!(
                result.energy.total.to_bits(),
                initial.energy.total.to_bits()
            );
            assert_eq!(
                result.run.memory_limit_bytes,
                memory.parse::<u64>().unwrap() << 30
            );
            assert_eq!(result.run.intent.as_deref(), Some("campaign"));
        }
        cleanup(&root);
    }
}

#[test]
fn failed_campaign_jobs_are_recorded_but_not_memoized_and_do_not_stop_reuse() {
    let root = root("failure");
    let path = root.join("campaign.qdb");
    let good = job("good");
    let mut bad = job("bad");
    bad.method.basis = "nonexistent-basis".into();
    let ids = {
        let queue = Campaign::open(&path).unwrap();
        [
            queue.add(&good).unwrap(),
            queue.add(&bad).unwrap(),
            queue.add(&good).unwrap(),
        ]
    };
    let done = campaign(&root, "2", "1");
    assert_eq!(done.status.code(), Some(1), "{done:?}");
    {
        let queue = Campaign::open(&path).unwrap();
        assert_eq!(queue.count(JobStatus::Done).unwrap(), 2);
        assert_eq!(queue.count(JobStatus::Failed).unwrap(), 1);
        assert!(queue.result(ids[1]).unwrap().unwrap().error.is_some());
        assert!(queue.result(ids[2]).unwrap().unwrap().run.cached);
        let store = SqliteStore::open(&path).unwrap();
        assert_eq!(store.len().unwrap(), 1);
        assert!(
            store
                .lookup(&CacheKey::of(&bad).unwrap())
                .unwrap()
                .is_none()
        );
    }
    cleanup(&root);
}

#[test]
fn overlapping_runners_do_not_execute_owned_rows_or_overcount_completions() {
    let root = root("claim-ownership");
    let path = root.join("campaign.qdb");
    let (owned, pending) = {
        let queue = Campaign::open(&path).unwrap();
        let owned = queue.add(&job("already owned")).unwrap();
        assert!(queue.try_claim(owned).unwrap());
        (owned, queue.add(&job("pending")).unwrap())
    };
    let spawn = || {
        command(&root, "2")
            .args(["campaign", "--db", "campaign.qdb", "--memory-gib", "1"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap()
    };
    let first = spawn();
    let second = spawn();
    let outputs = [
        first.wait_with_output().unwrap(),
        second.wait_with_output().unwrap(),
    ];
    let completed: usize = outputs
        .iter()
        .map(|output| {
            assert!(output.status.success(), "{output:?}");
            let stderr = String::from_utf8_lossy(&output.stderr);
            let summary = stderr
                .lines()
                .find(|line| line.ends_with(" done, 0 failed"))
                .unwrap_or_else(|| panic!("missing successful summary: {stderr}"));
            summary
                .strip_prefix("qemicore: ")
                .unwrap()
                .split_whitespace()
                .next()
                .unwrap()
                .parse::<usize>()
                .unwrap()
        })
        .sum();
    // Either scheduling order is valid, but together the runners must perform
    // exactly one completion. The deterministic two-connection library test
    // separately forces a stale pending snapshot before the losing claim.
    assert_eq!(completed, 1);
    {
        let queue = Campaign::open(&path).unwrap();
        assert_eq!(queue.count(JobStatus::Running).unwrap(), 1);
        assert_eq!(queue.count(JobStatus::Done).unwrap(), 1);
        assert_eq!(queue.count(JobStatus::Pending).unwrap(), 0);
        assert!(queue.result(owned).unwrap().is_none());
        let result = queue.result(pending).unwrap().unwrap();
        assert_eq!(result.run.intent.as_deref(), Some("pending"));
        assert!(!result.run.cached);
        assert_eq!(SqliteStore::open(&path).unwrap().len().unwrap(), 1);
    }
    cleanup(&root);
}
