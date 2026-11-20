//! The SQLite campaign container, end to end.
//!
//! The container is the third of the three, and the one a 10⁴-job campaign
//! needs. These tests drive it through the library and then through the binary,
//! because "reachable from the CLI" is part of what counts as
//! shipped — a container the engine can read but nobody can run is the same
//! partial state point-group symmetry was in.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::Status;
use qemicore::workflow;
use qemicore::workflow::container::sqlite::{Campaign, JobStatus};
use std::path::PathBuf;
use std::process::Command;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("qemicore-campaign");
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let path = dir.join(name);
    let _ = std::fs::remove_file(&path);
    path
}

fn spec(basis: &str) -> JobSpec {
    JobSpec::from_json(&format!(
        r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74\n"}},
            "method":{{"method":"RHF","basis":"{basis}"}}}}"#
    ))
    .expect("spec")
}

fn binary() -> Option<PathBuf> {
    let mut dir = std::env::current_exe().ok()?;
    dir.pop();
    dir.pop();
    let path = dir.join(format!("qemicore{}", std::env::consts::EXE_SUFFIX));
    path.is_file().then_some(path)
}

/// A campaign runs its jobs and stores results that agree with a direct run.
///
/// The agreement is the assertion that matters: a container is a *view*, so a
/// job run through it must produce the same number as the same job run alone.
/// Anything else would mean the container had acquired an opinion about the
/// calculation.
#[test]
#[allow(
    clippy::float_cmp,
    reason = "a container must not perturb the number at all; approximate equality would pass on a container that did"
)]
fn a_campaign_result_matches_a_direct_run() {
    let path = scratch("agree.qdb");
    let job = spec("STO-3G");
    let id = {
        let campaign = Campaign::open(&path).expect("open");
        campaign.add(&job).expect("add")
    };

    let direct = workflow::execute(&Ctx::new(), &job).expect("direct run");

    let mut campaign = Campaign::open(&path).expect("reopen");
    let pending = campaign.with_status(JobStatus::Pending).expect("pending");
    assert_eq!(pending.len(), 1);
    let via_container = workflow::execute(&Ctx::new(), &pending[0].spec).expect("container run");
    campaign.finish(id, &via_container).expect("finish");

    assert_eq!(
        direct.energy.total, via_container.energy.total,
        "a container must not change the calculation it carries"
    );

    let stored = campaign.result(id).expect("read").expect("present");
    assert_eq!(
        stored.energy.total, direct.energy.total,
        "the stored result must be the result, not a lossy summary of it"
    );
    assert_eq!(campaign.count(JobStatus::Pending).expect("count"), 0);
    assert_eq!(campaign.count(JobStatus::Done).expect("count"), 1);
}

/// **A failing job does not stop the campaign**, and is recorded as failed.
///
/// One bad geometry in position 300 ending a 10⁴-job sweep is the behaviour
/// that makes people write their own runner. The failure has to land in its own
/// row, structured, with the rest of the sweep continuing.
#[test]
fn a_failure_is_recorded_and_the_sweep_continues() {
    let Some(bin) = binary() else { return };
    let path = scratch("mixed.qdb");
    {
        let campaign = Campaign::open(&path).expect("open");
        campaign.add(&spec("STO-3G")).expect("add");
        campaign.add(&spec("nonexistent-basis")).expect("add");
        campaign.add(&spec("6-31G")).expect("add");
    }

    let out = Command::new(bin)
        .args(["campaign", "--db"])
        .arg(&path)
        .output()
        .expect("spawn");
    let stderr = String::from_utf8_lossy(&out.stderr);

    // The summary must count the failure. It is derived from each result's own
    // status, not from whether `execute` returned `Err` — most refusals come
    // back as `Ok` carrying a failed result, and counting the `Err` arm
    // reported "3 done, 0 failed" for a sweep with a dead job in it.
    assert!(
        stderr.contains("2 done, 1 failed"),
        "campaign summary must count the failure: {stderr}"
    );

    let campaign = Campaign::open(&path).expect("reopen");
    assert_eq!(campaign.count(JobStatus::Done).expect("count"), 2);
    assert_eq!(campaign.count(JobStatus::Failed).expect("count"), 1);
    assert_eq!(
        campaign.count(JobStatus::Pending).expect("count"),
        0,
        "every job must leave the queue, including the one that failed"
    );

    // The failed row carries a structured error, not an empty placeholder.
    let failed = campaign.result(2).expect("read").expect("present");
    assert_eq!(failed.status, Status::Fail);
    assert!(
        failed.error.is_some(),
        "a failed result must carry the error that caused it"
    );
}

/// Rerunning a finished campaign does nothing, because nothing is pending.
///
/// The property that makes a campaign resumable after a crash or a cancel: the
/// queue is the record of what is left, so restarting the runner is safe rather
/// than a way to double-count work.
#[test]
fn rerunning_a_finished_campaign_is_a_no_op() {
    let Some(bin) = binary() else { return };
    let path = scratch("resume.qdb");
    {
        let campaign = Campaign::open(&path).expect("open");
        campaign.add(&spec("STO-3G")).expect("add");
    }

    for pass in 1..=2 {
        let out = Command::new(bin.clone())
            .args(["campaign", "--db"])
            .arg(&path)
            .output()
            .expect("spawn");
        let stderr = String::from_utf8_lossy(&out.stderr);
        let expected = if pass == 1 { "1 pending" } else { "0 pending" };
        assert!(
            stderr.contains(expected),
            "pass {pass} expected {expected}: {stderr}"
        );
    }

    let campaign = Campaign::open(&path).expect("reopen");
    assert_eq!(campaign.count(JobStatus::Done).expect("count"), 1);
}

/// `--db` is required, and its absence says so.
#[test]
fn a_campaign_without_a_database_is_refused() {
    let Some(bin) = binary() else { return };
    let out = Command::new(bin).arg("campaign").output().expect("spawn");
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("--db"), "{stderr}");
}

/// **A cache hit is bitwise identical to a fresh run.**
///
/// Driven through the binary because `--store` is a CLI flag and the property
/// is about the document a caller receives. It is the whole promise of the
/// store, and it is what found that `serde_json` did not round-trip `f64`
/// exactly: the two results differed by 2 ulp on the nuclear repulsion energy
/// until `float_roundtrip` was enabled. Writing a result file and never reading
/// it back never performs this comparison.
#[test]
fn a_cache_hit_is_bitwise_identical_to_a_fresh_run() {
    let Some(bin) = binary() else { return };
    let db = scratch("cache.qdb");
    let request = scratch("cache.in.json");
    std::fs::write(
        &request,
        r#"{"mol":{"geom":"3\nwater\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n"},
            "method":{"method":"RHF","basis":"6-31G"}}"#,
    )
    .expect("write");

    let mut documents = Vec::new();
    for pass in 0..2 {
        let out = scratch(&format!("cache.out{pass}.json"));
        let status = Command::new(bin.clone())
            .args(["run", "-r"])
            .arg(&request)
            .arg("-o")
            .arg(&out)
            .arg("--store")
            .arg(&db)
            .status()
            .expect("spawn");
        assert!(status.success());
        let text = std::fs::read_to_string(&out).expect("result");
        documents.push(serde_json::from_str::<serde_json::Value>(&text).expect("parse"));
    }

    assert_eq!(documents[0]["run"]["cached"], serde_json::Value::Null);
    assert_eq!(documents[1]["run"]["cached"], serde_json::json!(true));

    // Everything but the fields that describe *this invocation* must match, and
    // as JSON values, so the comparison is over the serialized bits a consumer
    // actually reads rather than over parsed floats.
    for document in &mut documents {
        let run = document["run"].as_object_mut().expect("run");
        run.remove("wall_seconds");
        run.remove("cached");
    }
    assert_eq!(
        documents[0], documents[1],
        "a cache hit must be the same calculation, to the last bit"
    );
}

/// Without `--store`, nothing is cached and nothing changes.
///
/// The store is required to be entirely optional, so the no-store path must
/// be exactly what it was before the store existed.
#[test]
fn a_run_without_a_store_is_never_cached() {
    let Some(bin) = binary() else { return };
    let request = scratch("nostore.in.json");
    std::fs::write(
        &request,
        r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74\n"},
            "method":{"method":"RHF","basis":"STO-3G"}}"#,
    )
    .expect("write");
    let out = scratch("nostore.out.json");
    let status = Command::new(bin)
        .args(["run", "-r"])
        .arg(&request)
        .arg("-o")
        .arg(&out)
        .status()
        .expect("spawn");
    assert!(status.success());
    let value: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out).expect("read")).expect("parse");
    assert_eq!(
        value["run"]["cached"],
        serde_json::Value::Null,
        "an uncached run's document must be unchanged from before the store existed"
    );
}
