//! Execution context — the parameter threaded through every long-running call.
//!
//! This is the single most expensive decision to defer: adding
//! `ctx: &Ctx` to two hundred signatures after the fact is a change nobody
//! schedules, so the features get bolted on as globals instead — and global
//! mutable state is incompatible with thread-safe parallelism
//! over molecules within one process, because two concurrent jobs would share
//! one provenance log.
//!
//! So `Ctx` exists from commit 1 and is passed by reference everywhere, even
//! while several of its fields are stubs. The signature is what is expensive to
//! add later; the implementations behind it are not.
//!
//! ```ignore
//! pub fn scf(mol: &Molecule, ctx: &Ctx) -> Result<ScfResult> {
//!     let ctx = ctx.child("scf");
//!     for it in 0..max_iter {
//!         ctx.check_cancelled()?;
//!         ctx.progress(Progress::iteration(it, energy));
//!         // ...
//!     }
//! }
//! ```

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::error::{QError, Result};

mod budget;

/// Cooperative cancellation flag, checked at task-graph boundaries.
///
/// Cancellation is cooperative rather than pre-emptive because the engine
/// requires deterministic task graphs: killing work mid-reduction would leave
/// partial accumulations whose visibility depends on timing.
#[derive(Debug, Default)]
pub struct CancelToken {
    cancelled: AtomicBool,
}

impl CancelToken {
    /// A fresh, un-cancelled token.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Request cancellation. Idempotent and callable from any thread.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    /// Whether cancellation has been requested.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }
}

/// The typed payload of a progress event: a partial result, or a stage edge.
///
/// # Why partial results are typed rather than a string
///
/// A caller that wants to plot SCF convergence, or to show which displacement a
/// gradient is on, needs the *numbers*, and a formatted line makes them parse
/// prose back into floats. Each variant therefore carries what the loop already
/// computed and previously discarded — the SCF residual is the clearest case:
/// `rhf::run_with` computes it every iteration to test convergence and, before
/// this existed, threw it away rather than reporting it.
///
/// # Why stage edges live here too
///
/// [`Detail::Enter`] and [`Detail::Leave`] are the tracing hook. A host that
/// wants `tracing` or OpenTelemetry spans bridges these two events to its own
/// span API — which is why this workspace takes no tracing dependency: the
/// hook is the contract, and which telemetry stack consumes it is the host's
/// business, not the engine's. `Leave` carries elapsed microseconds, and that
/// is the one number in this file that is **not** reproducible run to run. It is
/// safe only because a progress event is non-authoritative by construction:
/// nothing may be reconstructed from the stream, and no timing reaches the
/// result or the content hash.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Detail {
    /// No payload. What [`Ctx::progress`] emits, and the default.
    None,
    /// One SCF iteration: the total energy and the commutator residual that
    /// convergence is tested against.
    ScfIteration {
        /// Total energy after this iteration, in Hartree.
        energy: f64,
        /// Norm of `FDS − SDF`, the quantity compared against the convergence
        /// threshold.
        residual: f64,
    },
    /// One finished Cartesian energy-gradient component (analytic or numerical).
    GradientComponent {
        /// Atom index.
        atom: usize,
        /// Cartesian axis, `0..3`.
        axis: usize,
        /// The component, in Hartree per Bohr.
        value: f64,
    },
    /// One finished cycle of a geometry optimization.
    ///
    /// The longest-running job shape this engine has — one converged SCF per
    /// cycle, or `6N + 1` of them when the gradient underneath is a finite
    /// difference — so a caller watching a stream needs to see the geometry
    /// settling rather than a single stage that lasts minutes.
    OptCycle {
        /// Total energy at the end of this cycle, in Hartree.
        energy: f64,
        /// Largest gradient component after the step, in Hartree per Bohr,
        /// with rigid-body motion projected out.
        max_force: f64,
        /// Largest Cartesian displacement taken this cycle, in Bohr.
        max_displacement: f64,
    },
    /// One finished rung of a basis-set ladder, before extrapolation.
    LadderRung {
        /// Cardinal number of the rung (2 for double zeta, and upward).
        cardinal: u32,
        /// Reference energy at this rung, in Hartree.
        reference: f64,
        /// Correlation energy at this rung, in Hartree; zero when the method
        /// has none.
        correlation: f64,
    },
    /// A stage was entered. Emitted by [`Ctx::stage`].
    Enter,
    /// A stage was left, after this many microseconds. Emitted when the
    /// [`Stage`] guard drops, including when it drops during unwinding.
    Leave {
        /// Elapsed wall time. Not reproducible; see the type docs.
        micros: u64,
    },
}

/// A progress event. Explicitly ephemeral and non-authoritative: the
/// result file is the only source of truth, so nothing may be
/// reconstructed from a progress stream.
#[derive(Debug, Clone)]
pub struct Progress {
    /// Scope path, e.g. `scf/diis`.
    pub stage: String,
    /// Iteration index within the stage, when meaningful.
    pub iteration: Option<u64>,
    /// Current value being converged, when meaningful.
    pub value: Option<f64>,
    /// Fraction complete in `0.0..=1.0`, when knowable.
    pub fraction: Option<f64>,
    /// Typed payload: a partial result, or a stage edge.
    pub detail: Detail,
}

/// Sink for progress events. The CLI renders these as JSONL for the Qemica
/// engine contract; tests use a no-op.
pub trait ProgressSink: Send + Sync {
    /// Receive one progress event. Implementations must not block.
    fn emit(&self, progress: &Progress);
}

/// Discards everything. The default, so progress costs nothing when unused.
#[derive(Debug, Default)]
pub struct NullProgress;

impl ProgressSink for NullProgress {
    fn emit(&self, _progress: &Progress) {}
}

/// Byte budget for large allocations.
///
/// Every allocation above [`MemoryBudget::THRESHOLD`] goes through here rather
/// than through a bare `Vec::with_capacity`, because the memory classes
/// deterministically fix out-of-core blocking and admission control must know a
/// job's footprint before it starts. Both require allocation to be observable,
/// and retrofitting that means auditing every allocation in the numerics.
#[derive(Debug)]
pub struct MemoryBudget {
    limit: u64,
    used: AtomicU64,
}

impl MemoryBudget {
    /// Allocations at or above this size must be accounted.
    pub const THRESHOLD: u64 = 1 << 20; // 1 MiB

    /// A budget with the given ceiling in bytes.
    #[must_use]
    pub fn new(limit_bytes: u64) -> Self {
        Self {
            limit: limit_bytes,
            used: AtomicU64::new(0),
        }
    }

    /// An effectively unbounded budget, for tests and small interactive jobs.
    #[must_use]
    pub fn unlimited() -> Self {
        Self::new(u64::MAX)
    }

    /// The ceiling, in bytes.
    ///
    /// Recorded in the run's provenance rather than in its identity. A memory
    /// limit is a constraint on *running* the calculation, not a description of
    /// it: the same job under two limits computes the same thing, and one of the
    /// two may simply fail to finish. Folding it into the content hash would
    /// fork the run id for calculations that are identical, which is exactly
    /// what the id exists not to do.
    ///
    /// The rule that keeps this honest as the engine grows: if a future version
    /// *chooses an algorithm* by how much memory it has — an integral-direct
    /// path when the stored one will not fit, say — then the chosen algorithm
    /// belongs in the hash. The constraint that produced the choice still does
    /// not. Today nothing branches on it; the budget only refuses allocations.
    #[must_use]
    pub fn limit(&self) -> u64 {
        self.limit
    }

    /// Would an allocation of `bytes` fit right now? Does **not** reserve.
    ///
    /// This is the right primitive when the allocation is handed back to the
    /// caller, because the callee cannot know when it dies and so cannot release
    /// it. Reserving in that position is what an earlier version did, and since
    /// nothing ever released, the counter only climbed: a numerical gradient,
    /// which runs `6N` SCF calculations in sequence, would exhaust any finite
    /// budget after a handful of displacements despite never holding more than
    /// one ERI array at a time.
    ///
    /// Use [`MemoryBudget::reserve`] — or better, `qemicore_tensor::workspace::Reservation` —
    /// when the memory's lifetime is a scope you control.
    ///
    /// # Errors
    /// Returns [`QError::MemoryExceeded`] when the allocation would not fit.
    pub fn check(&self, bytes: u64) -> Result<()> {
        let used = self.used.load(Ordering::Relaxed);
        if used.saturating_add(bytes) > self.limit {
            return Err(QError::MemoryExceeded {
                requested_bytes: bytes,
                available_bytes: self.limit.saturating_sub(used),
            });
        }
        Ok(())
    }

    /// Reserve `bytes`, or fail with [`QError::MemoryExceeded`].
    ///
    /// Every reservation must be matched by a [`MemoryBudget::release`], which
    /// is why `qemicore_tensor::workspace::Reservation` exists and is the
    /// preferred path. It cannot be linked from here: it lives in a crate that
    /// depends on this one.
    ///
    /// Concurrency note: admission is a compare-exchange loop, so of two
    /// threads racing at the ceiling exactly one wins — never both, and the
    /// total can never pass the limit or wrap. (An earlier version added first
    /// and rolled back, which both double-refused at the ceiling and let the
    /// counter wrap transiently on overflow.)
    ///
    /// # Errors
    /// Returns [`QError::MemoryExceeded`] when the reservation would exceed the
    /// ceiling.
    pub fn reserve(&self, bytes: u64) -> Result<()> {
        // A compare-exchange loop rather than add-then-rollback: the old form
        // let `used` wrap on overflow for the window between the add and the
        // rollback, and a concurrent `check` in that window read a tiny total
        // and admitted an allocation the budget should have refused.
        let mut current = self.used.load(Ordering::Relaxed);
        loop {
            let Some(next) = current.checked_add(bytes) else {
                return Err(QError::MemoryExceeded {
                    requested_bytes: bytes,
                    available_bytes: self.limit.saturating_sub(current),
                });
            };
            if next > self.limit {
                return Err(QError::MemoryExceeded {
                    requested_bytes: bytes,
                    available_bytes: self.limit.saturating_sub(current),
                });
            }
            match self.used.compare_exchange_weak(
                current,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Ok(()),
                Err(actual) => current = actual,
            }
        }
    }

    /// Release a previous reservation.
    pub fn release(&self, bytes: u64) {
        self.used.fetch_sub(bytes, Ordering::Relaxed);
    }

    /// Bytes currently reserved.
    #[must_use]
    pub fn used(&self) -> u64 {
        self.used.load(Ordering::Relaxed)
    }
}

/// Determinism tier in force for this run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeterminismTier {
    /// Resource-independent results. The default and the promise.
    Strong,
    /// Discrete, logged, bit-replayable choices (memory class fixes blocking).
    Recorded,
    /// Reduction ordering relaxed. Opt-in, flagged in provenance, never default.
    FastMath,
}

/// Shared, immutable-per-run state.
#[derive(Debug)]
struct CtxInner {
    // Behind its own Arc so a builder that replaces `CtxInner` — as
    // `with_memory_limit` must, to swap the budget — can carry the token
    // forward. When this was a plain field, `with_memory_limit` silently minted
    // a fresh token, so a watcher holding a clone taken before the limit was
    // set could cancel a run that no longer listened.
    cancel: Arc<CancelToken>,
    memory: MemoryBudget,
    // A funded child keeps its parent's quota charged through every clone.
    _parent_memory: Option<budget::ParentReservation>,
    tier: DeterminismTier,
}

/// A scope path behind a thin pointer.
///
/// `Arc<str>` would be the natural type and is a fat pointer, two words. This
/// is one, and the word it saves is where [`Ctx`] keeps its seed — so a
/// handle is the size it was before the seed moved onto it. That size is not
/// cosmetic: see the test `the_handle_is_the_size_it_was_before_it_carried_the_seed`.
#[derive(Debug)]
struct Scope(Box<str>);

/// Execution context: cancellation, progress, memory budget, seed, determinism
/// tier, and (once wired) the provenance recorder.
///
/// Cheap to clone; [`Ctx::child`] creates a nested scope so the scope path
/// records call structure automatically rather than by hand.
#[derive(Clone)]
pub struct Ctx {
    inner: Arc<CtxInner>,
    progress: Arc<dyn ProgressSink>,
    scope: Arc<Scope>,
    /// Seeds counter-based RNG so stochastic methods are independent of thread
    /// placement and timing.
    ///
    /// On the handle, beside the scope and the progress sink, and not in the
    /// shared inner state: a seed is a property of the calculation a handle
    /// is passed to, where the budget and the cancellation token are
    /// properties of the run that every handle must share. Kept here, a
    /// handle can be given a seed without leaving the budget it draws from.
    seed: u64,
}

impl std::fmt::Debug for Ctx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ctx")
            .field("scope", &self.scope())
            .field("tier", &self.inner.tier)
            .field("cancelled", &self.inner.cancel.is_cancelled())
            .finish_non_exhaustive()
    }
}

impl Default for Ctx {
    fn default() -> Self {
        Self::new()
    }
}

impl Ctx {
    /// A context with an unlimited budget, no progress sink, seed 0, and the
    /// strong determinism tier. Suitable for tests and small jobs.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(CtxInner {
                cancel: Arc::new(CancelToken::new()),
                memory: MemoryBudget::unlimited(),
                _parent_memory: None,
                tier: DeterminismTier::Strong,
            }),
            progress: Arc::new(NullProgress),
            scope: Arc::new(Scope("root".into())),
            seed: 0,
        }
    }

    /// Replace the progress sink.
    #[must_use]
    pub fn with_progress(mut self, sink: Arc<dyn ProgressSink>) -> Self {
        self.progress = sink;
        self
    }

    /// Set the memory ceiling, in bytes.
    ///
    /// The default from [`Ctx::new`] is unlimited, which suits tests and library
    /// embedding where the host already controls memory. A *process* has no such
    /// backstop, so the CLI sets a real limit: without one, a system too large
    /// for the machine aborts in the allocator with no result file and an exit
    /// code the caller cannot interpret. A structured `MEM_EXCEEDED` naming the
    /// figure is worth far more than an OOM kill.
    ///
    /// This builder starts an independent budget; it does not reserve from the
    /// old one. Use [`Self::reserve_memory`] for a parent-funded workspace.
    #[must_use]
    pub fn with_memory_limit(self, limit_bytes: u64) -> Self {
        Self {
            inner: Arc::new(CtxInner {
                // The one field that must NOT be rebuilt: every clone taken
                // before this call keeps cancelling the same run after it.
                cancel: Arc::clone(&self.inner.cancel),
                memory: MemoryBudget::new(limit_bytes),
                _parent_memory: None,
                tier: self.inner.tier,
            }),
            progress: self.progress,
            scope: self.scope,
            seed: self.seed,
        }
    }

    /// Set the root seed that [`Self::seed`] returns.
    ///
    /// The seed belongs to this handle and to every child, clone and funded
    /// workspace taken from it afterwards; everything else is shared as it
    /// was. The returned context draws on the same memory budget, with its
    /// use so far and any parent funding, and answers to the same
    /// cancellation token — whether or not other handles to that state
    /// exist. Handles taken earlier keep the seed they had.
    ///
    /// That is what lets a job runner seed the context it was handed from
    /// the job's own document (`ctx.clone().with_seed(spec.rng_seed)`)
    /// without forking the budget the caller is accounting against.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// A nested scope. The path accumulates (`root` → `root/scf` →
    /// `root/scf/diis`) so provenance and errors carry location without every
    /// call site restating it.
    #[must_use]
    pub fn child(&self, name: &str) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            progress: Arc::clone(&self.progress),
            scope: Arc::new(Scope(format!("{}/{}", self.scope.0, name).into_boxed_str())),
            seed: self.seed,
        }
    }

    /// Current scope path.
    #[must_use]
    pub fn scope(&self) -> &str {
        &self.scope.0
    }

    /// The determinism tier in force.
    #[must_use]
    pub fn tier(&self) -> DeterminismTier {
        self.inner.tier
    }

    /// Root seed for counter-based RNG.
    #[must_use]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// The memory budget.
    #[must_use]
    pub fn memory(&self) -> &MemoryBudget {
        &self.inner.memory
    }

    /// The cancellation token, for handing to a controlling thread.
    #[must_use]
    pub fn cancel_token(&self) -> &CancelToken {
        &self.inner.cancel
    }

    /// Fail if cancellation has been requested. Call at task boundaries.
    ///
    /// # Errors
    /// Returns [`QError::Cancelled`] when the token is set.
    pub fn check_cancelled(&self) -> Result<()> {
        if self.inner.cancel.is_cancelled() {
            return Err(QError::Cancelled {
                stage: self.scope.0.to_string(),
            });
        }
        Ok(())
    }

    /// Emit a progress event tagged with the current scope.
    pub fn progress(&self, iteration: Option<u64>, value: Option<f64>, fraction: Option<f64>) {
        self.emit(iteration, value, fraction, Detail::None);
    }

    /// Emit a progress event carrying a typed partial result.
    ///
    /// `value` is left to the caller rather than derived from `detail`, because
    /// which number a progress bar should track is a presentation question and
    /// the loop knows the answer. An SCF iteration reports its energy as
    /// `value` *and* inside the detail; that duplication is deliberate, so a
    /// consumer that understands no variant still gets the headline number.
    pub fn partial(
        &self,
        iteration: Option<u64>,
        value: Option<f64>,
        fraction: Option<f64>,
        detail: Detail,
    ) {
        self.emit(iteration, value, fraction, detail);
    }

    /// Enter a named stage, emitting [`Detail::Enter`] now and [`Detail::Leave`]
    /// when the returned guard drops.
    ///
    /// The guard owns a child context, so the enter/leave pair and everything
    /// emitted between them share one scope path — which is what makes the two
    /// edges pair up unambiguously in a stream from a nested calculation.
    ///
    /// Leave is emitted from `Drop`, so it survives the early `?` returns that
    /// are the normal exit from these paths. A hand-written "emit at the end"
    /// would be skipped by exactly the failures a caller most wants to see the
    /// timing of.
    #[must_use = "the stage ends when the guard drops; binding it to `_` ends it immediately"]
    pub fn stage(&self, name: &str) -> Stage {
        let ctx = self.child(name);
        ctx.emit(None, None, None, Detail::Enter);
        Stage {
            ctx,
            start: std::time::Instant::now(),
        }
    }

    fn emit(
        &self,
        iteration: Option<u64>,
        value: Option<f64>,
        fraction: Option<f64>,
        detail: Detail,
    ) {
        self.progress.emit(&Progress {
            stage: self.scope.0.to_string(),
            iteration,
            value,
            fraction,
            detail,
        });
    }
}

/// RAII guard for a named stage, from [`Ctx::stage`].
///
/// Dereferencing it gives the child [`Ctx`] to pass onward, so a stage is one
/// line at the top of a function rather than a wrapper around its body.
#[derive(Debug)]
pub struct Stage {
    ctx: Ctx,
    start: std::time::Instant,
}

impl Stage {
    /// The child context for this stage.
    #[must_use]
    pub fn ctx(&self) -> &Ctx {
        &self.ctx
    }
}

impl std::ops::Deref for Stage {
    type Target = Ctx;

    fn deref(&self) -> &Ctx {
        &self.ctx
    }
}

impl Drop for Stage {
    fn drop(&mut self) {
        let micros = u64::try_from(self.start.elapsed().as_micros()).unwrap_or(u64::MAX);
        self.ctx.emit(None, None, None, Detail::Leave { micros });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The handle's size is pinned.** Code above this crate holds a `Ctx`
    /// by value inside the records it admits memory for, and prices that
    /// admission with `size_of` — `qemicore-resource`'s factory optimizers
    /// do, for every candidate — so the layout of a handle reaches admitted
    /// byte counts, and through them fingerprints that are frozen
    /// (`qec_scheme_factory`). Moving the seed from the shared state onto the
    /// handle therefore had to be size-neutral: the scope went behind a thin
    /// pointer to make room. This is the size of the three pointers the
    /// handle was before — the shared state, the progress sink, an
    /// `Arc<str>` scope — and a change that grows or shrinks it changes
    /// those counts.
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn the_handle_is_the_size_it_was_before_it_carried_the_seed() {
        use std::mem::size_of;
        assert_eq!(size_of::<Ctx>(), 40);
        assert_eq!(
            size_of::<Ctx>(),
            size_of::<Arc<()>>() + size_of::<Arc<dyn ProgressSink>>() + size_of::<Arc<str>>()
        );
        // The scope is one word and the seed takes the other.
        assert_eq!(
            size_of::<Arc<Scope>>() + size_of::<u64>(),
            size_of::<Arc<str>>()
        );
    }

    #[test]
    fn child_scopes_accumulate() {
        let ctx = Ctx::new();
        let child = ctx.child("scf").child("diis");
        assert_eq!(child.scope(), "root/scf/diis");
    }

    #[test]
    fn a_seed_set_while_building_keeps_the_budget_and_its_use() {
        let ctx = Ctx::new().with_memory_limit(4 << 20);
        assert_eq!(ctx.seed(), 0);
        ctx.memory().reserve(2 << 20).expect("fits");
        let seeded = ctx.with_seed(7);
        assert_eq!(seeded.seed(), 7);
        assert_eq!(seeded.memory().limit(), 4 << 20);
        assert_eq!(seeded.memory().used(), 2 << 20);
        assert_eq!(seeded.child("sim").seed(), 7);
    }

    #[test]
    fn a_seed_set_on_a_shared_context_keeps_the_token_and_the_ceiling() {
        let ctx = Ctx::new().with_memory_limit(4 << 20);
        let earlier = ctx.clone();
        let seeded = ctx.with_seed(9);
        assert_eq!(seeded.seed(), 9);
        assert_eq!(earlier.seed(), 0);
        assert_eq!(seeded.memory().limit(), 4 << 20);
        earlier.cancel_token().cancel();
        assert!(seeded.check_cancelled().is_err());
    }

    /// A seed set on a context other handles already share does not fork the
    /// budget: a reservation through either handle is seen through both, and
    /// the two together cannot pass the one ceiling. This is what lets a job
    /// runner seed the context it was handed by reference.
    #[test]
    fn a_seed_set_on_a_shared_context_shares_its_budget() {
        let ctx = Ctx::new().with_memory_limit(4 << 20);
        ctx.memory().reserve(1 << 20).expect("fits");
        let seeded = ctx.clone().with_seed(11);
        assert_eq!(seeded.seed(), 11);
        assert_eq!(ctx.seed(), 0);
        assert_eq!(seeded.memory().used(), 1 << 20);
        seeded.memory().reserve(2 << 20).expect("fits");
        assert_eq!(ctx.memory().used(), 3 << 20);
        let refused = ctx
            .memory()
            .reserve(2 << 20)
            .expect_err("over the one ceiling");
        assert_eq!(refused.code(), "MEM_EXCEEDED");
        seeded.memory().release(2 << 20);
        ctx.memory().release(1 << 20);
        assert_eq!(seeded.memory().used(), 0);
        // Children, clones and funded workspaces of the seeded handle carry
        // its seed; a memory limit set afterwards keeps it too.
        assert_eq!(seeded.child("sim").seed(), 11);
        assert_eq!(seeded.clone().seed(), 11);
        assert_eq!(seeded.reserve_memory(1024).expect("workspace").seed(), 11);
        assert_eq!(seeded.with_memory_limit(1 << 20).seed(), 11);
    }

    #[test]
    fn cancellation_propagates_to_children() {
        let ctx = Ctx::new();
        let child = ctx.child("scf");
        assert!(child.check_cancelled().is_ok());
        ctx.cancel_token().cancel();
        let err = child
            .check_cancelled()
            .expect_err("must observe parent cancellation");
        assert_eq!(err.code(), "CANCELLED");
    }

    #[test]
    fn budget_rejects_over_limit_and_restores_on_failure() {
        let budget = MemoryBudget::new(1000);
        budget.reserve(600).expect("first fits");
        let err = budget.reserve(600).expect_err("second must not fit");
        assert_eq!(err.code(), "MEM_EXCEEDED");
        // A failed reservation must not consume budget.
        assert_eq!(budget.used(), 600);
    }

    /// Setting a memory limit must not disconnect earlier clones' cancellation.
    ///
    /// `with_memory_limit` rebuilds the inner state to swap the budget, and it
    /// used to mint a fresh token in the process — so a watcher that cloned the
    /// context before the limit was set was cancelling a run that no longer
    /// listened. Both directions are asserted, because a token shared one way
    /// and rebuilt the other is exactly the bug.
    #[test]
    fn a_memory_limit_does_not_replace_the_cancel_token() {
        let before = Ctx::new();
        let watcher = before.clone();
        let limited = before.with_memory_limit(1 << 30);

        watcher.cancel_token().cancel();
        assert!(
            limited.check_cancelled().is_err(),
            "a cancel through a pre-limit clone no longer reaches the run"
        );

        let a = Ctx::new();
        let limited = a.clone().with_memory_limit(1 << 30);
        limited.cancel_token().cancel();
        assert!(
            a.check_cancelled().is_err(),
            "a cancel through the limited context no longer reaches earlier clones"
        );
    }
}
