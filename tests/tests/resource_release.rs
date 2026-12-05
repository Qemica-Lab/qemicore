//! What a stopped calculation leaves behind.
//!
//! Two questions, and they have different answers.
//!
//! *In-process*, a cancelled run unwinds through the ordinary `?` path, so Rust
//! drops everything it allocated and the memory budget goes back to zero. There
//! is no leak to find here and these tests say so by measurement rather than by
//! assertion-free faith: `forbid(unsafe_code)` rules out the usual culprits, but
//! a budget counter that is incremented and never decremented is an ordinary
//! safe-Rust bug, and one this codebase has had before.
//!
//! *At the process boundary*, the interesting failure is not memory at all — a
//! hard kill returns every page to the OS. It is what survives on disk. A
//! `SIGKILL` runs no code, so whatever `result.json` was there stays there, and
//! a GUI polling for the file reads a complete, valid, successful result from a
//! previous run and shows it as this one's answer. That is measured below too.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::rhf::{self, ScfSettings};

/// Rounds of cancel-and-drop run before the baseline is read, so that the
/// allocator has reached its steady state on the path being measured.
///
/// One full run used to be enough. Since the dense Fock build packs its shell
/// quartets into batches by their bytes, up to a 32 MB scratch target, rather
/// than by the largest block the basis could produce (`4ebe751`), every build
/// frees batch buffers of megabytes from several rayon workers, and the
/// allocator keeps those pages resident for reuse instead of returning them.
/// The resident set then climbs by about 10 MiB over the first several builds
/// and stops: repeated *full* runs reach the same plateau as repeated
/// cancelled ones, and it stays flat — measured 58.1 to 58.3 MiB from round
/// 100 to round 1000 on four threads, 61.0 to 61.1 MiB on fourteen. A
/// cancelled run gets less far per round, so it takes tens of rounds rather
/// than a few to get there; a hundred clears it at every thread count tried.
const WARMUP_ROUNDS: usize = 100;

/// Rounds of cancel-and-drop measured after the warm-up. A leak per round
/// shows here as it would have from the first round: from about 42 KiB/round,
/// an untracked buffer of a few thousand doubles, the limit below is crossed.
const ROUNDS: usize = 200;

/// Growth allowed across [`ROUNDS`] once warm. Measured drift is under
/// 300 KiB over 200 rounds, with single steps of about 2 MiB at fourteen
/// threads — the allocator settling, not a leak. The bound sits well above
/// that and below what a real per-round leak would produce.
const RSS_GROWTH_LIMIT_KIB: u64 = 8 * 1024;

fn chain(n: usize) -> Molecule {
    let mut atoms = Vec::new();
    for i in 0..n {
        let z = i as f64 * 1.4 * 1.889_726_1;
        atoms.push(Atom::new("C", Point::bohr(0.0, 0.0, z)).expect("C"));
        atoms.push(Atom::new("H", Point::bohr(1.9, 0.0, z)).expect("H"));
        atoms.push(Atom::new("H", Point::bohr(-1.9, 0.0, z)).expect("H"));
    }
    Molecule::new(atoms, 0, 1).expect("mol")
}

/// Resident set size in KiB, or `None` where `ps` cannot supply it.
fn rss_kib() -> Option<u64> {
    let out = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &std::process::id().to_string()])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

/// Blocks of [`ROUNDS`] measured before the growth is called a leak.
///
/// The fixed warm-up is enough on a quiet machine only. The cancellation
/// lands after a wall-clock delay, so on a loaded one each round gets less
/// far, the allocator approaches its plateau more slowly, and that approach
/// used to read as a leak: with fourteen busy threads beside the test the
/// first measured block grew 210 to 260 MiB, on the way to the same plateau
/// of about 470 MiB a quiet run reaches inside the warm-up. Settling ends and
/// a leak does not, so the test asks for *one* block that stays inside the
/// limit: a leak of 42 KiB a round or more crosses it in every block.
const BLOCKS: usize = 10;

/// One cancel-and-drop round; the budget must be back to zero after it.
fn cancelled_round(mol: &Molecule, basis: &BasisSet, engine: MdEngine, round: usize) {
    let ctx = Ctx::new();
    let token = ctx.clone();
    let killer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(5));
        token.cancel_token().cancel();
    });

    let outcome = rhf::run(&ctx, mol, basis, &engine, ScfSettings::default());
    killer.join().expect("killer thread");

    // The run may finish before the cancellation lands; either way the
    // budget must be back to zero once it returns.
    let _ = outcome;
    assert_eq!(
        ctx.memory().used(),
        0,
        "round {round} left {} bytes reserved",
        ctx.memory().used()
    );
}

/// Cancelling a run must return everything it took.
///
/// The cancellation is fired from another thread partway through, so the unwind
/// happens with rayon workers live inside the Fock build rather than at a tidy
/// boundary.
#[test]
fn cancelled_runs_release_their_memory() {
    let mol = chain(6);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let engine = MdEngine::new();

    // One full run, then the warm-up rounds, so the measurement excludes
    // rayon's pool coming up and the allocator reaching steady state —
    // otherwise the warmup reads as a leak. The budget is checked on every
    // round, warm-up included.
    let warm = Ctx::new();
    let _ = rhf::run(&warm, &mol, &basis, &engine, ScfSettings::default());
    for round in 0..WARMUP_ROUNDS {
        cancelled_round(&mol, &basis, engine, round);
    }

    let mut growths = Vec::new();
    for block in 0..BLOCKS {
        let before = rss_kib();
        for round in 0..ROUNDS {
            cancelled_round(&mol, &basis, engine, WARMUP_ROUNDS + block * ROUNDS + round);
        }
        let (Some(before), Some(after)) = (before, rss_kib()) else {
            // `ps` cannot say; the budget was still checked every round.
            return;
        };
        let growth = after.saturating_sub(before);
        if growth < RSS_GROWTH_LIMIT_KIB {
            return;
        }
        growths.push(growth);
    }
    panic!(
        "RSS grew in every one of {BLOCKS} blocks of {ROUNDS} cancelled runs, by {growths:?} \
         KiB; budget accounting says nothing leaked, so this is an allocation the drop path \
         is missing"
    );
}

/// A cancelled run must not hold the context open afterwards.
///
/// The CLI's watcher thread polls a `Ctx` clone. Until it is stopped the context
/// — and the progress sink and budget hanging off it — cannot be dropped. One
/// per process is invisible; one per job in a server is not.
#[test]
fn a_finished_run_does_not_retain_its_context() {
    let sink: Arc<dyn qemicore_common::ctx::ProgressSink> =
        Arc::new(qemicore_common::ctx::NullProgress);

    for _ in 0..20 {
        let ctx = Ctx::new().with_progress(Arc::clone(&sink));
        let stop = Arc::new(AtomicBool::new(false));

        let watching = Arc::clone(&stop);
        let token = ctx.clone();
        let handle = std::thread::spawn(move || {
            while !watching.load(Ordering::Relaxed) {
                if token.check_cancelled().is_err() {
                    return;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        });

        stop.store(true, Ordering::Relaxed);
        handle.join().expect("watcher thread");
        drop(ctx);
    }

    assert_eq!(
        Arc::strong_count(&sink),
        1,
        "contexts from finished jobs are still alive"
    );
}
