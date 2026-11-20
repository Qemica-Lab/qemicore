//! Parent-funded workspace quotas, with ownership spanning context clones.
use super::{Arc, Ctx, CtxInner, MemoryBudget, QError, Result};

#[cfg(test)]
mod tests;

#[derive(Debug)]
pub(super) struct ParentReservation {
    parent: Arc<CtxInner>,
    bytes: u64,
}

impl Drop for ParentReservation {
    fn drop(&mut self) {
        self.parent.memory.release(self.bytes);
    }
}

impl Ctx {
    /// Reserve a positive workspace quota and return its capped execution context.
    ///
    /// The full quota is charged atomically to this context, even below the usual
    /// small-allocation threshold. Native reservations using the returned context
    /// consume its independent quota, not a second charge against this budget.
    /// Its last clone or descendant releases the parent charge; retaining a clone
    /// therefore cannot release the quota early. Nested quotas work the same way.
    /// Cancellation, progress sink, scope, seed and determinism tier are inherited.
    ///
    /// This bounds accounted reservations, not process RSS or untracked small
    /// allocations, and does not promise that a numerical operation will finish.
    /// Output that outlives this context needs its own retained admission. Unlike
    /// this method, [`Self::with_memory_limit`] explicitly starts an independent,
    /// unfunded budget and must not replace a workflow's funded workspace.
    ///
    /// # Errors
    /// Zero is invalid. Insufficient parent capacity or cancellation returns no
    /// workspace and leaves no parent charge. Concurrent cancellation is checked
    /// again after construction; any constructed reservation is then dropped.
    pub fn reserve_memory(&self, bytes: u64) -> Result<Self> {
        self.check_cancelled()?;
        if bytes == 0 {
            return Err(QError::InvalidInput {
                field: "ctx.workspace_bytes".into(),
                message: "a reserved workspace requires a positive quota".into(),
            });
        }
        self.inner.memory.reserve(bytes)?;
        let reservation = ParentReservation {
            parent: Arc::clone(&self.inner),
            bytes,
        };
        let workspace = Self {
            inner: Arc::new(CtxInner {
                cancel: Arc::clone(&self.inner.cancel),
                memory: MemoryBudget::new(bytes),
                _parent_memory: Some(reservation),
                tier: self.inner.tier,
            }),
            progress: Arc::clone(&self.progress),
            scope: Arc::clone(&self.scope),
            seed: self.seed,
        };
        workspace.check_cancelled()?;
        Ok(workspace)
    }
}
