//! Cancelling a running process.
//!
//! The library has been cancellable for a while, but until now nothing could set
//! the token from outside the process: a caller's only option was to kill the
//! job, losing the result file and breaking the promise that every run explains
//! itself.
//!
//! Driven through the real binary with exact child PIDs. Shell-based probing was
//! tried first and repeatedly measured the wrong thing — `pkill -f` and
//! `pgrep -f` also match the wrapping subshell, so the signal went to the shell
//! instead of the engine and the job quietly ran to completion.

use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

fn binary() -> Option<PathBuf> {
    let mut dir = std::env::current_exe().ok()?;
    dir.pop();
    dir.pop();
    let path = dir.join(format!("qemicore{}", std::env::consts::EXE_SUFFIX));
    path.is_file().then_some(path)
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("qemicore-cancellation");
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir.join(name)
}

/// A chain long enough that the job outlives the moment we cancel it.
///
/// 16 carbons is 112 basis functions — a couple of seconds in release, longer in
/// debug, which is the profile these tests usually run under.
fn long_job(path: &PathBuf) {
    let mut rows = Vec::new();
    for i in 0..16 {
        let z = f64::from(i) * 1.4 * 1.889_726_1;
        rows.push(format!("C 0 0 {z:.4}"));
        rows.push(format!("H 1.9 0 {z:.4}"));
        rows.push(format!("H -1.9 0 {z:.4}"));
    }
    let geom = rows.join("\\n");
    std::fs::write(
        path,
        format!(
            r#"{{"mol":{{"geom":"{geom}\n","charge":0,"mult":1}},
                 "method":{{"method":"HF","basis":"STO-3G"}}}}"#
        ),
    )
    .expect("write request");
}

fn spawn(request: &PathBuf, output: &PathBuf, extra: &[&str]) -> Option<Child> {
    let bin = binary()?;
    let _ = std::fs::remove_file(output);
    Command::new(bin)
        .arg("run")
        .arg("--request")
        .arg(request)
        .arg("--output")
        .arg(output)
        .args(extra)
        .stderr(Stdio::null())
        .stdout(Stdio::null())
        .spawn()
        .ok()
}

/// Spawn without clearing the output first.
///
/// [`spawn`] removes the output file, which is convenient for every other test
/// here and fatal for the stale-result one: the harness would be doing the
/// cleanup the engine is supposed to do, and the test would pass against code
/// that has the bug. It did, the first time it was written.
#[cfg(unix)]
fn spawn_keeping_output(request: &PathBuf, output: &PathBuf) -> Option<Child> {
    let bin = binary()?;
    Command::new(bin)
        .arg("run")
        .arg("--request")
        .arg(request)
        .arg("--output")
        .arg(output)
        .stderr(Stdio::null())
        .stdout(Stdio::null())
        .spawn()
        .ok()
}

/// Send a signal to one exact pid. Unix only.
#[cfg(unix)]
fn signal(child: &Child, name: &str) {
    Command::new("kill")
        .arg(format!("-{name}"))
        .arg(child.id().to_string())
        .status()
        .expect("kill");
}

/// Read the result file's status and error code.
fn outcome(output: &PathBuf) -> Option<(String, String)> {
    let text = std::fs::read_to_string(output).ok()?;
    let value: serde_json::Value = serde_json::from_str(&text).ok()?;
    Some((
        value["status"].as_str()?.to_string(),
        value["error"]["code"].as_str().unwrap_or("").to_string(),
    ))
}

/// Let the job get properly under way before cancelling it.
///
/// A sleep, and deliberately so. The phase these tests cancel is the ERI build,
/// which now emits a stage `enter` edge at its start — but only under
/// `--stream partial`, and a *start* edge says the phase began, not how far
/// through it is, so there is still nothing to poll for progress. On
/// `long_job`'s 48-atom chain it outlasts this delay by more than an order of
/// magnitude, which is what makes a fixed sleep safe. The guard that keeps the margin
/// honest is [`assert_cancel_landed`]: if hardware ever gets fast enough that
/// the job finishes first, the test fails loudly telling the maintainer to
/// grow the job, instead of passing vacuously against a completed run.
const RUN_IN: Duration = Duration::from_millis(700);

/// Refuse the vacuous pass: a cancel that arrived after completion proves
/// nothing about cancellation.
#[track_caller]
fn assert_cancel_landed(status: &str) {
    assert_ne!(
        status, "ok",
        "the job completed before the cancel landed; long_job is no longer \
         long enough on this machine — grow the chain in long_job()"
    );
}

#[cfg(unix)]
#[test]
fn sigint_cancels_gracefully_and_still_writes_a_result() {
    let request = scratch("sigint.json");
    long_job(&request);
    let output = scratch("sigint-out.json");
    let Some(mut child) = spawn(&request, &output, &[]) else {
        return;
    };

    std::thread::sleep(RUN_IN);
    let started = Instant::now();
    signal(&child, "INT");
    let status = child.wait().expect("wait");
    let elapsed = started.elapsed();

    assert_eq!(status.code(), Some(130), "SIGINT must exit 130");
    let (state, code) = outcome(&output).expect("a cancelled run still writes a result");
    assert_cancel_landed(&state);
    assert_eq!(state, "fail");
    assert_eq!(code, "CANCELLED");
    assert!(
        elapsed < Duration::from_secs(30),
        "took {elapsed:?} to stop after the signal"
    );
}

#[cfg(unix)]
#[test]
fn sigterm_cancels_gracefully_and_still_writes_a_result() {
    let request = scratch("sigterm.json");
    long_job(&request);
    let output = scratch("sigterm-out.json");
    let Some(mut child) = spawn(&request, &output, &[]) else {
        return;
    };

    std::thread::sleep(RUN_IN);
    signal(&child, "TERM");
    let status = child.wait().expect("wait");

    assert_eq!(
        status.code(),
        Some(130),
        "SIGTERM maps to the same cancelled code"
    );
    let (state, code) = outcome(&output).expect("a cancelled run still writes a result");
    assert_cancel_landed(&state);
    assert_eq!(state, "fail");
    assert_eq!(code, "CANCELLED");
}

/// The portable route, and the only one on Windows where termination cannot be
/// caught. Exercised on every platform, unlike the signal paths.
#[test]
fn a_cancel_file_stops_the_job_on_every_platform() {
    let request = scratch("cancelfile.json");
    long_job(&request);
    let output = scratch("cancelfile-out.json");
    let flag = scratch("STOP");
    let _ = std::fs::remove_file(&flag);

    let Some(mut child) = spawn(
        &request,
        &output,
        &["--cancel-file", flag.to_str().expect("utf8")],
    ) else {
        return;
    };

    std::thread::sleep(RUN_IN);
    std::fs::write(&flag, b"stop").expect("create cancel file");
    let status = child.wait().expect("wait");
    let _ = std::fs::remove_file(&flag);

    assert_eq!(
        status.code(),
        Some(130),
        "the cancel file must stop the job"
    );
    let (state, code) = outcome(&output).expect("a cancelled run still writes a result");
    assert_cancel_landed(&state);
    assert_eq!(state, "fail");
    assert_eq!(code, "CANCELLED");
}

/// Cancelling must be faster than letting the job finish, or it is not
/// cancellation — it is waiting with extra steps.
#[test]
fn cancelling_is_faster_than_completing() {
    let request = scratch("timing.json");
    long_job(&request);
    let output = scratch("timing-out.json");

    // Uncancelled baseline.
    let Some(mut child) = spawn(&request, &output, &[]) else {
        return;
    };
    let started = Instant::now();
    child.wait().expect("wait");
    let full = started.elapsed();

    // Only meaningful if the job is long enough to interrupt.
    if full < RUN_IN * 2 {
        return;
    }

    let flag = scratch("STOP-timing");
    let _ = std::fs::remove_file(&flag);
    let Some(mut child) = spawn(
        &request,
        &output,
        &["--cancel-file", flag.to_str().expect("utf8")],
    ) else {
        return;
    };
    let started = Instant::now();
    std::thread::sleep(RUN_IN);
    std::fs::write(&flag, b"stop").expect("flag");
    child.wait().expect("wait");
    let cancelled = started.elapsed();
    let _ = std::fs::remove_file(&flag);

    assert!(
        cancelled < full,
        "cancelled run took {cancelled:?} against an uncancelled {full:?} — the \
         request was not acted on"
    );
}

/// No cancellation request means the job runs to completion, so the watcher
/// cannot be stopping things on its own.
#[test]
fn an_uncancelled_job_completes_normally() {
    let request = scratch("normal.json");
    std::fs::write(
        &request,
        r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.7414\n"},
            "method":{"method":"HF","basis":"STO-3G"}}"#,
    )
    .expect("write");
    let output = scratch("normal-out.json");
    let Some(mut child) = spawn(&request, &output, &["--cancel-file", "/nonexistent-flag"]) else {
        return;
    };
    let status = child.wait().expect("wait");
    assert_eq!(status.code(), Some(0), "an uncancelled job must succeed");
    let (state, _) = outcome(&output).expect("result written");
    assert_eq!(state, "ok");
}

/// Repeated signals must not produce a confusing status.
///
/// The second signal takes the immediate-exit path, which by design skips the
/// result file — someone signalling twice has stopped asking politely, and
/// honouring that costs the file. Which path a given run takes is a race
/// against the graceful stop finishing first, so both are accepted; what is
/// asserted is that the exit code is 130 either way and that any file left
/// behind is a well-formed cancelled result rather than a truncated one.
#[cfg(unix)]
#[test]
fn repeated_signals_still_terminate_cleanly() {
    let request = scratch("double.json");
    long_job(&request);

    for (trial, gap) in [10u64, 40, 120].iter().enumerate() {
        let output = scratch(&format!("double-out-{trial}.json"));
        let Some(mut child) = spawn(&request, &output, &[]) else {
            return;
        };
        std::thread::sleep(RUN_IN);
        signal(&child, "INT");
        std::thread::sleep(Duration::from_millis(*gap));
        // The process may already be gone; sending to a dead pid is harmless.
        signal(&child, "INT");
        let status = child.wait().expect("wait");

        assert_eq!(
            status.code(),
            Some(130),
            "gap {gap}ms: repeated SIGINT must still exit 130, got {status:?}"
        );
        if let Some((state, code)) = outcome(&output) {
            assert_eq!(state, "fail", "gap {gap}ms");
            assert_eq!(code, "CANCELLED", "gap {gap}ms");
        }
    }
}

/// A hard kill must not leave the previous run's result behind.
///
/// `SIGKILL` runs no code — no unwind, no handler, no write. Whatever is on disk
/// when it lands is what the caller reads next. Before the outputs were cleared
/// at startup, that was the *previous* job's `result.json`: complete, valid,
/// `status: ok`, and a different molecule's energy. A GUI cannot distinguish
/// that from a real answer, which makes it worse than a crash. It can
/// distinguish a missing file.
#[test]
#[cfg(unix)]
fn a_hard_kill_does_not_leave_a_stale_result() {
    let Some(_) = binary() else { return };

    let quick = scratch("stale-quick.json");
    std::fs::write(
        &quick,
        r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74\n","charge":0,"mult":1},
             "method":{"method":"HF","basis":"STO-3G"}}"#,
    )
    .expect("write request");

    let slow = scratch("stale-slow.json");
    long_job(&slow);
    let output = scratch("stale-result.json");

    // A completed run leaves a good result file.
    let mut first = spawn(&quick, &output, &[]).expect("spawn");
    first.wait().expect("wait");
    let (status, _) = outcome(&output).expect("the quick job must write a result");
    assert_eq!(status, "ok", "setup failed: the quick job did not succeed");

    // Kill a different job writing to the same path, without the harness
    // clearing it first — the engine must do that itself.
    let mut second = spawn_keeping_output(&slow, &output).expect("spawn");

    // Wait for the engine to clear the file rather than sleeping a fixed
    // interval. A fixed 400 ms was the first attempt and it failed under
    // `cargo test` while passing under `--release`: an unoptimized binary needs
    // ~450 ms to get from `exec` to the clear, against ~8 ms optimized, so the
    // kill was landing before the code under test had run. Polling measures the
    // engine instead of the build profile, and still fails — by timing out —
    // if the clear never happens.
    let deadline = Instant::now() + Duration::from_secs(20);
    while output.exists() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }

    signal(&second, "KILL");
    second.wait().expect("wait");

    assert!(
        !output.exists(),
        "a killed job left a result file behind; a caller would read it as this \
         run's answer"
    );
}

/// A result file must never be observable half-written.
///
/// The outputs go through a temporary and a rename, so a reader either sees the
/// whole file or no file. The `.part` temporary must not survive either.
#[test]
fn results_are_written_whole() {
    let Some(_) = binary() else { return };

    let request = scratch("atomic-request.json");
    std::fs::write(
        &request,
        r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74\n","charge":0,"mult":1},
             "method":{"method":"HF","basis":"STO-3G"}}"#,
    )
    .expect("write request");
    let output = scratch("atomic-result.json");

    let mut child = spawn(&request, &output, &[]).expect("spawn");
    child.wait().expect("wait");

    let (status, _) = outcome(&output).expect("result");
    assert_eq!(status, "ok");

    let part = scratch("atomic-result.json.part");
    assert!(!part.exists(), "the temporary file was left behind");
}
