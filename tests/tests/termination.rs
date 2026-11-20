//! How runs end when they end badly.
//!
//! A calculation can stop for reasons that have nothing to do with chemistry —
//! an unwritable path, a system too large for the machine, a bug. Each of those
//! must terminate the way the engine contract promises: a structured code, a
//! matching exit status, and a result file the GUI can display.
//!
//! These are driven through the actual binary rather than the library, because
//! the failure modes being checked (exit codes, file writes, panics crossing the
//! process boundary) do not exist at the library level.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Locate the built `qemicore` binary next to the test executable.
fn binary() -> Option<PathBuf> {
    let mut dir = std::env::current_exe().ok()?;
    dir.pop(); // deps/
    dir.pop(); // debug/ or release/
    // With the platform suffix: without it every test in this file silently
    // vacuous-passed on Windows, because `qemicore` (no `.exe`) never exists
    // there and `binary()` returning `None` reads as "skip".
    let path = dir.join(format!("qemicore{}", std::env::consts::EXE_SUFFIX));
    path.is_file().then_some(path)
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("qemicore-termination");
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir.join(name)
}

fn write_request(path: &Path, body: &str) {
    std::fs::write(path, body).expect("write request");
}

const H2: &str = r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.7414\n"},
                     "method":{"method":"HF","basis":"STO-3G"}}"#;

/// Run the binary, returning `(exit_code, stderr)`.
fn run(args: &[&str]) -> Option<(i32, String)> {
    let bin = binary()?;
    let out = Command::new(bin)
        .args(args)
        .output()
        .expect("spawn qemicore");
    Some((
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    ))
}

/// The regression that motivated this file.
///
/// When the result file could not be written, the CLI printed the failure to
/// stderr and then exited **0**. A caller trusting the exit code would go on to
/// read a missing file — or worse, a *stale* one left by an earlier run at the
/// same path, silently treating old numbers as new ones. Writing the outputs is
/// part of the job, so its failure is the job's failure.
#[test]
fn unwritable_output_fails_with_an_io_status() {
    let request = scratch("unwritable.json");
    write_request(&request, H2);
    let Some((code, stderr)) = run(&[
        "run",
        "--request",
        request.to_str().expect("utf8"),
        "--output",
        "/nonexistent-directory-qemicore/out.json",
    ]) else {
        return; // binary not built in this profile
    };
    assert_eq!(
        code, 74,
        "expected the IO exit code, got {code}\nstderr: {stderr}"
    );
    assert!(
        stderr.contains("IO"),
        "stderr should name the code: {stderr}"
    );
}

/// A stale file at the output path must not be mistaken for this run's result.
/// This is the concrete harm the previous test guards against.
#[test]
fn a_stale_result_is_never_passed_off_as_fresh() {
    let request = scratch("stale.json");
    write_request(&request, H2);
    let output = scratch("stale-out");
    // A directory where a file is expected: the write fails, and whatever the
    // caller finds at that path is not this run's output.
    std::fs::create_dir_all(&output).expect("dir");
    let Some((code, _)) = run(&[
        "run",
        "--request",
        request.to_str().expect("utf8"),
        "--output",
        output.to_str().expect("utf8"),
    ]) else {
        return;
    };
    assert_ne!(code, 0, "a failed write must not report success");
}

/// A malformed request is a *reported* failure, and one that still leaves a
/// result file behind — the GUI has to be able to show why.
#[test]
fn malformed_input_writes_a_result_and_exits_nonzero() {
    let request = scratch("malformed.json");
    write_request(&request, r#"{"mol":{"#);
    let output = scratch("malformed-out.json");
    let _ = std::fs::remove_file(&output);

    let Some((code, stderr)) = run(&[
        "run",
        "--request",
        request.to_str().expect("utf8"),
        "--output",
        output.to_str().expect("utf8"),
    ]) else {
        return;
    };
    assert_eq!(code, 2, "INVALID_INPUT maps to exit 2; stderr: {stderr}");
    let written = std::fs::read_to_string(&output).expect("result file must exist even on failure");
    assert!(
        written.contains("INVALID_INPUT"),
        "result must carry the code: {written}"
    );
    assert!(
        written.contains("\"status\": \"fail\""),
        "status must be fail"
    );
}

/// A missing request file is an IO failure, not a parse failure — the codes must
/// distinguish them, because the remediations differ.
#[test]
fn missing_request_is_an_io_failure() {
    let Some((code, _)) = run(&[
        "run",
        "--request",
        "/nonexistent-request-qemicore.json",
        "--output",
        scratch("unused.json").to_str().expect("utf8"),
    ]) else {
        return;
    };
    assert_eq!(
        code, 74,
        "a missing input file is IO (74), not INVALID_INPUT (2)"
    );
}

/// A system too large for the memory ceiling must refuse politely.
///
/// Without a ceiling the dense-ERI array is simply allocated, and a system past
/// the machine's capacity is killed by the allocator — no result file, and an
/// exit code that means nothing to the caller. The CLI therefore runs with a
/// finite default budget so this becomes an ordinary `MEM_EXCEEDED`.
///
/// The dense build holds the 8-fold packed array, about `nbf^4` bytes, so 40
/// carbons (200 basis functions) need ~1.62 GB and cannot fit a 1 GiB
/// ceiling. The check runs *before* the integrals are computed, so the
/// refusal is fast rather than the machine grinding first. The job names the
/// dense build: at 200 functions the default is the fitted one.
#[test]
fn oversized_system_reports_a_memory_failure_rather_than_being_killed() {
    let mut geom = String::new();
    for i in 0..40 {
        let _ = write!(geom, "C 0 0 {:.3}\\n", f64::from(i) * 1.4);
    }
    let request = scratch("oversized.json");
    write_request(
        &request,
        &format!(
            r#"{{"mol":{{"geom":"{geom}","charge":0,"mult":1}},
                 "method":{{"method":"HF","basis":"STO-3G"}},
                 "engine":{{"fock":"dense"}}}}"#
        ),
    );
    let output = scratch("oversized-out.json");
    let _ = std::fs::remove_file(&output);

    let Some((code, stderr)) = run(&[
        "run",
        "--request",
        request.to_str().expect("utf8"),
        "--output",
        output.to_str().expect("utf8"),
        "--memory-gib",
        "1",
    ]) else {
        return;
    };
    assert_eq!(
        code, 12,
        "expected MEM_EXCEEDED (12) rather than an allocator kill; stderr: {stderr}"
    );
    assert!(
        stderr.contains("MEM_EXCEEDED"),
        "the refusal must name the code: {stderr}"
    );
    let written = std::fs::read_to_string(&output)
        .expect("a result file must exist even when the job is refused");
    assert!(
        written.contains("MEM_EXCEEDED"),
        "result must carry the code"
    );
}

/// A calculation that does not converge is still a *reported* outcome with a
/// result file — the diagnostics are what let a user act on it.
#[test]
fn non_convergence_still_writes_diagnostics() {
    // A linear carbon chain is a genuinely hard closed-shell case; whether it
    // converges or not, the contract is the same.
    let mut geom = String::new();
    for i in 0..12 {
        let _ = write!(geom, "C 0 0 {:.3}\\n", f64::from(i) * 1.4);
    }
    let request = scratch("hard.json");
    write_request(
        &request,
        &format!(
            r#"{{"mol":{{"geom":"{geom}","charge":0,"mult":1}},
                 "method":{{"method":"HF","basis":"STO-3G"}}}}"#
        ),
    );
    let output = scratch("hard-out.json");
    let _ = std::fs::remove_file(&output);

    let Some((code, stderr)) = run(&[
        "run",
        "--request",
        request.to_str().expect("utf8"),
        "--output",
        output.to_str().expect("utf8"),
    ]) else {
        return;
    };
    let written = std::fs::read_to_string(&output)
        .expect("a result file must exist whether or not the SCF converged");
    if code == 0 {
        assert!(written.contains("\"converged\": true"));
    } else {
        assert_eq!(code, 10, "SCF failures map to exit 10; stderr: {stderr}");
        assert!(
            written.contains("SCF_NO_CONV"),
            "the result must name why: {written}"
        );
        assert!(
            written.contains("\"iterations\""),
            "diagnostics must survive the failure"
        );
    }
}

/// Bad arguments are rejected before any work starts.
#[test]
fn argument_errors_are_reported_without_running() {
    for args in [
        vec!["run", "--memory-gib", "zero"],
        vec!["run", "--request", "x.json"], // no --output
        vec!["run", "--nonsense"],
    ] {
        let Some((code, _)) = run(&args) else { return };
        assert_eq!(
            code, 2,
            "argument error should be INVALID_INPUT (2): {args:?}"
        );
    }
}

/// Every published code maps to an in-range process exit status.
///
/// Exit codes cross the process boundary as `u8`, so a value above 255 would
/// wrap silently onto another code's meaning. Distinctness is not claimed and
/// does not hold: `SCF_NO_CONV`, `SCF_UNSTABLE` and `OPT_NO_CONV` share exit 10.
#[test]
fn published_exit_codes_are_in_range() {
    let Some((code, _)) = run(&["codes"]) else {
        return;
    };
    assert_eq!(code, 0);

    let bin = binary().expect("binary");
    let out = Command::new(bin).arg("codes").output().expect("spawn");
    let listing = String::from_utf8_lossy(&out.stdout);
    let mut seen = std::collections::BTreeMap::new();
    for line in listing.lines().skip(1) {
        let mut fields = line.split_whitespace();
        let (Some(code_name), Some(exit)) = (fields.next(), fields.next()) else {
            continue;
        };
        let exit: i32 = exit.parse().expect("exit code is numeric");
        assert!(
            (1..=255).contains(&exit),
            "{code_name} has exit {exit}, outside the range a process can return"
        );
        seen.insert(code_name.to_string(), exit);
    }
    assert!(seen.len() >= 10, "catalogue looks short: {seen:?}");
}

/// A running calculation must actually stop when cancelled.
///
/// Cancellation used to be checked only on entry to the Fock build and not at
/// all inside the eigensolver, so a caller who cancelled a large job would wait
/// for the current iteration to run to completion regardless. Both now check
/// inside their loops; this exercises the whole SCF through the library rather
/// than the CLI, since the process interface has no cancel signal yet.
///
/// The cancel is raised from the progress sink on the first iteration the SCF
/// reports, not from a timer on another thread: a timer can lose the race to a
/// fast machine, and then a run that never read the token converges and looks
/// like the legitimate outcome. Raised here it always lands mid-run, so the
/// only passing answer is `CANCELLED` with no second iteration reported. That
/// pins the token being observed at all; it does not tell which inner loop saw
/// it first.
#[test]
fn a_running_scf_stops_when_cancelled() {
    use qemicore_basis::BasisSet;
    use qemicore_common::ctx::{Ctx, Detail, Progress, ProgressSink};
    use qemicore_ints::MdEngine;
    use qemicore_mol::{Atom, Molecule, Point};
    use qemicore_scf::{ScfSettings, rhf};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    struct Watch {
        root: Ctx,
        iterations: AtomicUsize,
    }
    impl ProgressSink for Watch {
        fn emit(&self, p: &Progress) {
            if matches!(p.detail, Detail::ScfIteration { .. }) {
                self.iterations.fetch_add(1, Ordering::Relaxed);
                self.root.cancel_token().cancel();
            }
        }
    }

    // Big enough that the SCF takes real time, small enough for a test.
    let atoms: Vec<Atom> = (0..6)
        .flat_map(|i| {
            let z = 1.4 * f64::from(i) * 1.889_726_1;
            [
                Atom::new("C", Point::bohr(0.0, 0.0, z)).expect("C"),
                Atom::new("H", Point::bohr(1.9, 0.0, z)).expect("H"),
                Atom::new("H", Point::bohr(-1.9, 0.0, z)).expect("H"),
            ]
        })
        .collect();
    let mol = Molecule::new(atoms, 0, 1).expect("molecule");
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");

    let root = Ctx::new();
    let watch = Arc::new(Watch {
        root: root.clone(),
        iterations: AtomicUsize::new(0),
    });
    let outcome = rhf::run(
        &root.with_progress(watch.clone()),
        &mol,
        &basis,
        &MdEngine::new(),
        ScfSettings {
            max_iterations: 200,
            ..Default::default()
        },
    );

    match outcome {
        Err(e) => assert_eq!(e.code(), "CANCELLED", "unexpected failure: {e}"),
        // The first iteration cannot converge, so there is no race to excuse.
        Ok(result) => panic!(
            "the SCF ran on to a residual of {:e} past a cancel raised in its first iteration",
            result.residual
        ),
    }
    // Not a timing assertion: the run stopped at the next check, before it
    // reported a second iteration, instead of grinding on after being told to stop.
    assert_eq!(
        watch.iterations.load(Ordering::Relaxed),
        1,
        "the SCF kept iterating after it was cancelled"
    );
}
