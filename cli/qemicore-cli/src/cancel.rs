//! Cancellation at the process boundary.
//!
//! The library has been cancellable for a while — `Ctx` carries a token that the
//! Fock build checks per row and the eigensolver per sweep — but nothing could
//! *set* it from outside the process. A caller's only option was to kill the
//! job, which loses the result file and so breaks the engine contract's promise
//! that every run explains itself.
//!
//! Two mechanisms, because one does not cover the platforms this has to run on:
//!
//! | Mechanism | Where it works | Who uses it |
//! |---|---|---|
//! | `SIGINT` / `SIGTERM` | Unix | Ctrl-C, shell job control, process supervisors |
//! | `--cancel-file <path>` | everywhere | a GUI spawning the binary, including Windows |
//!
//! The file path exists because Windows has no catchable termination signal:
//! `TerminateProcess` cannot be intercepted, so a Windows GUI that killed the
//! job would get no result file at all. Watching for a file the caller creates
//! works identically on all three targets, which matters because Qemica ships
//! on all three.
//!
//! # What cancellation means here
//!
//! It is a *request*, honoured at the next check inside the numerics — not a
//! kill. The job unwinds through the ordinary error path, so it still writes a
//! `result.json` with status `fail` and code `CANCELLED`, and exits 130. That is
//! the whole point: a cancelled run is a reported outcome, not a hole.
//!
//! A second `SIGINT` or `SIGTERM` exits immediately with 130. Someone pressing
//! Ctrl-C twice has stopped asking politely, and honouring that costs the
//! result file — which is the correct trade at that point.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;

/// How often the watcher looks for a cancellation request.
///
/// Cancellation latency is this plus the in-loop granularity of whatever is
/// running (one Fock row, one Jacobi sweep). At 50 ms the poll dominates, and
/// it is still far below human reaction time — while costing nothing measurable
/// against a calculation.
const POLL: Duration = Duration::from_millis(50);

/// Exit status for a job stopped by a signal, matching `QError::Cancelled`.
///
/// 130 is the conventional `128 + SIGINT`. `SIGTERM` conventionally gives 143,
/// but the published catalogue maps *cancellation* to a single code so a
/// pipeline can branch on the outcome rather than on which signal produced it.
/// Only the Unix handlers use it: there is no signal to exit on elsewhere.
#[cfg(unix)]
const CANCELLED_EXIT: i32 = 130;

/// Stops the watcher thread when dropped.
///
/// Without this the watcher runs until the process exits, holding a clone of the
/// `Ctx` — so the context, its progress sink and its budget outlive the job.
/// For a one-shot CLI that costs one thread nobody notices. For anything that
/// runs more than one job in a process — the daemon and server modes,
/// or a host embedding the library — it is an unbounded leak of a thread
/// and a full context per job. Measured at 20 jobs: 16 threads before, 36 after,
/// none of them exiting.
#[must_use = "dropping the guard immediately stops the watcher"]
pub(crate) struct Watcher {
    stop: Arc<AtomicBool>,
}

impl Drop for Watcher {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// Start watching for cancellation requests.
///
/// Returns immediately; a background thread does the watching and sets the
/// context's token when a request arrives. Hold the returned [`Watcher`] for as
/// long as cancellation should be possible — dropping it stops the thread within
/// one [`POLL`].
///
/// # Errors
/// Returns [`QError::Internal`] if a signal handler cannot be installed —
/// worth reporting rather than swallowing, because a caller who asked for
/// cancellation and did not get it would wait indefinitely.
pub(crate) fn watch(ctx: &Ctx, cancel_file: Option<PathBuf>) -> Result<Watcher, QError> {
    let requested = Arc::new(AtomicBool::new(false));
    register_signals(&requested)?;

    let stop = Arc::new(AtomicBool::new(false));
    let token = ctx.clone();
    let watching = Arc::clone(&stop);
    std::thread::spawn(move || {
        while !watching.load(Ordering::Relaxed) {
            let by_signal = requested.load(Ordering::Relaxed);
            // `exists()` is false on any IO error, which is the right reading:
            // an unreadable path is not a cancellation request.
            let by_file = cancel_file.as_ref().is_some_and(|p| p.exists());
            if by_signal || by_file {
                token.cancel_token().cancel();
                return;
            }
            std::thread::sleep(POLL);
        }
    });
    Ok(Watcher { stop })
}

/// Install `SIGINT`/`SIGTERM` handlers that set `requested`.
///
/// Registration order matters. `register_conditional_shutdown` goes first so
/// that on the *first* signal it observes the flag still clear and does
/// nothing, leaving `register` to set it; on the second, it sees the flag set
/// and exits. Reversing them would make a single Ctrl-C an immediate kill.
#[cfg(unix)]
fn register_signals(requested: &Arc<AtomicBool>) -> Result<(), QError> {
    use signal_hook::consts::{SIGINT, SIGTERM};
    use signal_hook::flag;

    for signal in [SIGINT, SIGTERM] {
        flag::register_conditional_shutdown(signal, CANCELLED_EXIT, Arc::clone(requested))
            .map_err(|e| QError::Internal {
                location: "cli/cancel".into(),
                message: format!("cannot install the second-signal handler: {e}"),
            })?;
        flag::register(signal, Arc::clone(requested)).map_err(|e| QError::Internal {
            location: "cli/cancel".into(),
            message: format!("cannot install the signal handler: {e}"),
        })?;
    }
    Ok(())
}

/// Windows has no catchable termination signal, so `--cancel-file` is the only
/// route there. Stated as a no-op rather than silently omitted, so the platform
/// difference is visible in the code and not just the docs.
#[cfg(not(unix))]
fn register_signals(_requested: &Arc<AtomicBool>) -> Result<(), QError> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cancel_file_that_already_exists_cancels_promptly() {
        let path = std::env::temp_dir().join("qemicore-cancel-existing");
        std::fs::write(&path, b"stop").expect("create cancel file");

        let ctx = Ctx::new();
        let _guard = watch(&ctx, Some(path.clone())).expect("watch");

        // The watcher checks before its first sleep, so this needs only a moment.
        for _ in 0..100 {
            if ctx.check_cancelled().is_err() {
                let _ = std::fs::remove_file(&path);
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let _ = std::fs::remove_file(&path);
        panic!("an existing cancel file did not cancel the context");
    }

    #[test]
    fn a_cancel_file_appearing_later_cancels() {
        let path = std::env::temp_dir().join("qemicore-cancel-later");
        let _ = std::fs::remove_file(&path);

        let ctx = Ctx::new();
        let _guard = watch(&ctx, Some(path.clone())).expect("watch");
        assert!(
            ctx.check_cancelled().is_ok(),
            "must not cancel before the file exists"
        );

        std::fs::write(&path, b"stop").expect("create cancel file");
        for _ in 0..100 {
            if ctx.check_cancelled().is_err() {
                let _ = std::fs::remove_file(&path);
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let _ = std::fs::remove_file(&path);
        panic!("a cancel file appearing mid-run did not cancel the context");
    }

    /// The guard must stop the watcher, or a process that runs many jobs
    /// accumulates one live thread and one retained `Ctx` per job.
    #[test]
    fn dropping_the_guard_stops_the_watcher() {
        // The progress sink is the observable. `Ctx` holds it behind an `Arc`,
        // so a watcher still clutching a context clone shows up as an extra
        // strong reference — which is exactly the retention being tested.
        let sink: Arc<dyn qemicore::common::ctx::ProgressSink> =
            Arc::new(qemicore::common::ctx::NullProgress);
        let ctx = Ctx::new().with_progress(Arc::clone(&sink));
        assert_eq!(Arc::strong_count(&sink), 2, "ours plus the context's");

        let guard = watch(&ctx, None).expect("watch");
        drop(guard);
        std::thread::sleep(POLL * 4);

        assert!(
            ctx.check_cancelled().is_ok(),
            "stopping the watcher must not cancel the job"
        );
        assert_eq!(
            Arc::strong_count(&sink),
            2,
            "the watcher is still holding a context clone"
        );
    }

    #[test]
    fn no_cancel_file_leaves_the_context_running() {
        let ctx = Ctx::new();
        let _guard = watch(&ctx, None).expect("watch");
        std::thread::sleep(POLL * 3);
        assert!(
            ctx.check_cancelled().is_ok(),
            "a job with no cancellation request must keep running"
        );
    }
}
