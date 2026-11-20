//! The JSONL progress stream, end to end.
//!
//! `qemicore_common::report::jsonl` unit-tests the rendering of one event. These
//! tests check the properties that only exist for a whole run through the actual
//! binary: that the default stream a shipped Qemica build parses did not change
//! when partial results were added, that the richer stream carries what it
//! claims, and — the one that matters most — that **watching a calculation
//! cannot change its answer**.
//!
//! Driven through the binary rather than the library because `--stream` is a CLI
//! flag and the compatibility guarantee is about the bytes on a pipe.

use std::path::PathBuf;
use std::process::Command;

/// Locate the built `qemicore` binary next to the test executable.
///
/// The platform suffix is not optional: without it every test in this file
/// silently vacuous-passes on Windows, which is the trap `termination.rs`
/// documents having fallen into.
fn binary() -> Option<PathBuf> {
    let mut dir = std::env::current_exe().ok()?;
    dir.pop(); // deps/
    dir.pop(); // debug/ or release/
    let path = dir.join(format!("qemicore{}", std::env::consts::EXE_SUFFIX));
    path.is_file().then_some(path)
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("qemicore-progress-stream");
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir.join(name)
}

/// Water, small enough to run in a test and long enough to iterate.
const WATER: &str = r#"{"mol":{"geom":"3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587\n"},
                        "method":{"method":"RHF","basis":"STO-3G"}}"#;

/// Run one job, returning `(result_json, progress_lines)`.
fn run(tag: &str, extra: &[&str]) -> Option<(serde_json::Value, Vec<String>)> {
    let bin = binary()?;
    let request = scratch(&format!("{tag}.in.json"));
    let output = scratch(&format!("{tag}.out.json"));
    std::fs::write(&request, WATER).expect("write request");
    let _ = std::fs::remove_file(&output);

    let mut args: Vec<&str> = vec!["run", "-r", "", "-o", ""];
    let request_s = request.to_string_lossy().into_owned();
    let output_s = output.to_string_lossy().into_owned();
    args[2] = &request_s;
    args[4] = &output_s;
    args.extend_from_slice(extra);

    let out = Command::new(bin).args(&args).output().expect("spawn");
    assert!(
        out.status.success(),
        "{tag} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let lines: Vec<String> = String::from_utf8_lossy(&out.stderr)
        .lines()
        .filter(|l| l.starts_with('{'))
        .map(str::to_owned)
        .collect();
    let result = serde_json::from_str(&std::fs::read_to_string(&output).expect("result")).unwrap();
    Some((result, lines))
}

/// Every line is a JSON object, in both modes.
///
/// JSONL is one record per line, so a single malformed or split line breaks a
/// consumer reading with a strict parser — and it breaks it for the rest of the
/// run, not just for that event.
#[test]
fn every_line_parses_as_json() {
    for mode in [&[][..], &["--stream", "partial"][..]] {
        let Some((_, lines)) = run("parse", mode) else {
            return;
        };
        assert!(!lines.is_empty(), "no progress lines at all for {mode:?}");
        for line in &lines {
            serde_json::from_str::<serde_json::Value>(line)
                .unwrap_or_else(|e| panic!("unparseable line {line:?}: {e}"));
        }
    }
}

/// **The compatibility guarantee.** The default stream carries only the four
/// keys it carried before partial results and stage edges existed.
///
/// This is the test that catches the real regression this feature shipped with:
/// the stage guard around the integral build emitted `{"stage":"..."}` twice
/// per stage into the *default* stream — content-free lines injected into the
/// channel a shipped Qemica build is parsing. The unit test for the renderer
/// passed, because it only exercised the no-detail variant.
#[test]
fn the_default_stream_carries_no_new_keys() {
    const ALLOWED: [&str; 4] = ["stage", "iteration", "value", "fraction"];

    let Some((_, lines)) = run("default", &[]) else {
        return;
    };
    for line in &lines {
        let value: serde_json::Value = serde_json::from_str(line).unwrap();
        let object = value.as_object().expect("an object");
        for key in object.keys() {
            assert!(
                ALLOWED.contains(&key.as_str()),
                "the default stream gained the key {key:?}: {line}"
            );
        }
        // A line whose only key is `stage` says nothing and should not be on
        // the wire at all — that is precisely the shape the stage-edge bug had.
        assert!(
            object.len() > 1,
            "content-free progress line on the default stream: {line}"
        );
    }
}

/// The rich stream carries the SCF residual, which the loop used to discard.
///
/// The residual is the number a caller watching an SCF actually needs: the
/// energy can look settled for several iterations while the density is still
/// moving, so an energy-only stream shows a run that appears converged and is
/// not.
#[test]
fn the_partial_stream_carries_the_scf_residual() {
    let Some((result, lines)) = run("partial", &["--stream", "partial"]) else {
        return;
    };
    let residuals: Vec<f64> = lines
        .iter()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter(|v| v["partial"]["kind"] == "scf_iteration")
        .filter_map(|v| v["partial"]["residual"].as_f64())
        .collect();
    assert!(
        residuals.len() >= 3,
        "expected several SCF iterations, got {}",
        residuals.len()
    );
    assert!(
        residuals.last().unwrap() < residuals.first().unwrap(),
        "the residual must fall over an SCF that converged: {residuals:?}"
    );

    // The stream is not the source of truth, so the check that it is
    // honest is that its last energy agrees with the result file's.
    let streamed = lines
        .iter()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter_map(|v| v["partial"]["energy"].as_f64())
        .next_back()
        .expect("a final streamed energy");
    let recorded = result["energy"]["total"].as_f64().expect("total energy");
    assert!(
        (streamed - recorded).abs() < 1e-9,
        "streamed {streamed} vs recorded {recorded}"
    );
}

/// Stage edges bracket the integral build, and pair up.
///
/// The integral build was the longest silent stretch in the engine —
/// `cancellation.rs` has to `sleep` rather than poll for it, and says so. An
/// enter with no leave would be worse than silence, because a consumer would
/// show a stage running forever.
#[test]
fn stage_edges_pair_up() {
    let Some((_, lines)) = run("stages", &["--stream", "partial"]) else {
        return;
    };
    let mut open = 0_i32;
    let mut seen = 0_u32;
    for line in &lines {
        let value: serde_json::Value = serde_json::from_str(line).unwrap();
        match value["event"].as_str() {
            Some("enter") => {
                open += 1;
                seen += 1;
            }
            Some("leave") => {
                open -= 1;
                assert!(open >= 0, "a leave with no matching enter: {line}");
                assert!(
                    value["micros"].is_number(),
                    "leave must carry its elapsed time: {line}"
                );
            }
            _ => {}
        }
    }
    assert!(seen > 0, "no stage edges at all");
    assert_eq!(open, 0, "{open} stage(s) entered and never left");
}

/// **Watching a calculation cannot change it.**
///
/// The whole point of an observability feature is that it is free of the
/// numerics. Everything in the result must be identical between the two modes
/// except the wall time, which is not a property of the calculation.
#[test]
fn the_stream_mode_does_not_reach_the_result() {
    let Some((quiet, _)) = run("quiet", &[]) else {
        return;
    };
    let Some((loud, _)) = run("loud", &["--stream", "partial"]) else {
        return;
    };
    let (mut quiet, mut loud) = (quiet, loud);

    // Wall time is the one field that legitimately differs, and it is recorded
    // under `run` precisely because it describes running the calculation rather
    // than the calculation itself.
    for value in [&mut quiet, &mut loud] {
        if let Some(run) = value.get_mut("run").and_then(|r| r.as_object_mut()) {
            run.remove("wall_seconds");
        }
    }
    assert_eq!(
        quiet, loud,
        "the progress stream mode reached the result file"
    );
}

/// The run id is the same under both modes.
///
/// Stated separately from the whole-document comparison because it is the
/// specific promise that matters at campaign scale: a job re-run with different
/// telemetry must dedupe against the original, not fork it.
#[test]
fn the_stream_mode_does_not_fork_the_run_id() {
    let Some((quiet, _)) = run("id-quiet", &[]) else {
        return;
    };
    let Some((loud, _)) = run("id-loud", &["--stream", "partial"]) else {
        return;
    };
    assert_eq!(quiet["run"]["id"], loud["run"]["id"]);
    assert!(quiet["run"]["id"].is_string(), "no run id recorded at all");
}

/// An unknown `--stream` mode is refused rather than silently ignored.
///
/// A typo that falls back to the default gives a caller a stream missing the
/// data they asked for and no indication why.
#[test]
fn an_unknown_stream_mode_is_refused() {
    let Some(bin) = binary() else { return };
    let request = scratch("bad-mode.in.json");
    std::fs::write(&request, WATER).expect("write");
    let out = Command::new(bin)
        .args(["run", "-r"])
        .arg(&request)
        .args(["-o"])
        .arg(scratch("bad-mode.out.json"))
        .args(["--stream", "verbose"])
        .output()
        .expect("spawn");
    assert!(!out.status.success(), "an unknown mode must not succeed");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("summary") && stderr.contains("partial"),
        "the refusal must name the modes that do work: {stderr}"
    );
}
