//! Budgeted allocation.
//!
//! Large arrays are allocated through here, not through scattered
//! `Vec::with_capacity`. The memory classes deterministically fix
//! out-of-core blocking, and admission control must know a job's footprint
//! before it starts — both require allocation to be observable, and retrofitting
//! accounting means auditing every allocation site in the numerics.
//!
//! The discipline is the deliverable, not the sophistication: this is a thin
//! reservation guard today. See [`crate::dense::Matrix::zeros_budgeted`] for the
//! matrix path.

use qemicore_common::Result;
use qemicore_common::ctx::{Ctx, MemoryBudget};

/// A reservation that releases on drop, so an early `?` cannot leak budget.
#[derive(Debug)]
pub struct Reservation<'a> {
    budget: &'a MemoryBudget,
    bytes: u64,
}

impl<'a> Reservation<'a> {
    /// Reserve `bytes` against the context's budget.
    ///
    /// Allocations below [`MemoryBudget::THRESHOLD`] are not accounted: tracking
    /// every small vector would cost more than it reveals.
    ///
    /// # Errors
    /// Returns [`qemicore_common::QError::MemoryExceeded`] when over budget.
    pub fn new(ctx: &'a Ctx, bytes: u64) -> Result<Self> {
        if bytes >= MemoryBudget::THRESHOLD {
            ctx.memory().reserve(bytes)?;
            Ok(Self {
                budget: ctx.memory(),
                bytes,
            })
        } else {
            Ok(Self {
                budget: ctx.memory(),
                bytes: 0,
            })
        }
    }

    /// Bytes actually charged.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.budget.release(self.bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reservation_releases_on_drop() {
        let ctx = Ctx::new();
        let big = MemoryBudget::THRESHOLD * 4;
        {
            let _r = Reservation::new(&ctx, big).expect("reserve");
            assert_eq!(ctx.memory().used(), big);
        }
        assert_eq!(ctx.memory().used(), 0, "budget must be released on drop");
    }

    #[test]
    fn small_allocations_are_not_accounted() {
        let ctx = Ctx::new();
        let _r = Reservation::new(&ctx, 128).expect("reserve");
        assert_eq!(ctx.memory().used(), 0);
    }
}
