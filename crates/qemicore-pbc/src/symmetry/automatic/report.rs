//! Parent-admitted owned report; temporary native lineage never escapes.
mod convert;
mod records;
mod work;

use crate::{Crystal, lattice::invalid, symmetry::lifted};
use qemicore_common::{
    Result,
    ctx::{Ctx, MemoryBudget},
    hash::{ContentHash, content_hash},
    schema::automatic_symmetry::{Spec, report as wire},
};
use qemicore_tensor::workspace::Reservation;

// Every dynamic array is partitioned into the record families in the design
// contract. Fixed-size record trees have <64 value nodes, short fixed keys,
// 64-byte hashes and at most 40-byte exact integers. Includes Vec growth slack.
const RECORD_BYTES: u64 = 16_384;

/// Conservative charged output and serialization capacity, separate from workspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryPlan {
    /// Retained report allowance R, held until the owned report is dropped.
    pub retained_bytes: u64,
    /// Additional allowance R for one serialization or canonical hash operation.
    pub serialization_bytes: u64,
    /// Combined peak R + max(native workspace, serialization allowance).
    pub required_bytes: u64,
}

/// Immutable diagnostic document retaining a separate parent-funded reservation.
///
/// Geometry is copied only for the selected witness. Cloning the borrowed
/// document or retaining returned JSON strings is the caller's storage obligation.
pub struct Report<'ctx> {
    document: wire::Report,
    memory: MemoryPlan,
    ctx: &'ctx Ctx,
    _storage: Reservation<'ctx>,
}

impl std::fmt::Debug for Report<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Report")
            .field("document", &self.document)
            .field("memory", &self.memory)
            .finish_non_exhaustive()
    }
}

impl Report<'_> {
    /// Borrow the complete owned document without invalidating its storage bound.
    pub fn document(&self) -> &wire::Report {
        &self.document
    }

    /// Original conservative admitted capacity, not actual process RSS.
    pub fn memory_plan(&self) -> MemoryPlan {
        self.memory
    }

    /// Serialize after re-admitting scratch against the same parent context.
    /// Returned text is caller-owned and needs caller storage after return.
    ///
    /// # Errors
    /// Cancellation, current parent memory exhaustion or serialization failure.
    pub fn to_json(&self) -> Result<String> {
        self.ctx.check_cancelled()?;
        let _scratch = Reservation::new(self.ctx, self.memory.serialization_bytes)?;
        let text = serde_json::to_string(&self.document)
            .map_err(|e| invalid("symmetry.automatic.report", &e.to_string()))?;
        self.ctx.check_cancelled()?;
        Ok(text)
    }

    /// Hash the complete scientific report, excluding the workspace quota.
    ///
    /// # Errors
    /// Cancellation, current parent memory exhaustion or canonical serialization.
    pub fn content_hash(&self) -> Result<ContentHash> {
        self.ctx.check_cancelled()?;
        let _scratch = Reservation::new(self.ctx, self.memory.serialization_bytes)?;
        let hash = content_hash(&self.document, wire::SCHEMA)?;
        self.ctx.check_cancelled()?;
        Ok(hash)
    }
}

pub(super) fn plan(site_count: usize, spec: &Spec) -> Result<MemoryPlan> {
    super::controls(&spec.policy)?;
    if site_count == 0 || spec.workspace_bytes == 0 {
        return Err(invalid(
            "symmetry.automatic.report",
            "site count and workspace quota must be positive",
        ));
    }
    let p = &spec.policy;
    let records = [
        p.fitting.max_frames,
        p.fitting.max_groups,
        p.cross_validation.max_donors,
        p.cross_validation.max_checks,
        p.selection.max_comparisons,
        count(site_count)?,
        count(lifted::MAX_ORDER)?,
    ]
    .into_iter()
    .try_fold(0_u64, u64::checked_add);
    let retained_bytes = records
        .and_then(|n| n.checked_mul(RECORD_BYTES))
        .and_then(|n| n.checked_add(MemoryBudget::THRESHOLD))
        .ok_or_else(|| failure("report storage size overflow"))?;
    let required_bytes = retained_bytes
        .checked_add(spec.workspace_bytes.max(retained_bytes))
        .ok_or_else(|| failure("combined workspace/report size overflow"))?;
    Ok(MemoryPlan {
        retained_bytes,
        serialization_bytes: retained_bytes,
        required_bytes,
    })
}

pub(super) fn build<'ctx>(ctx: &'ctx Ctx, original: &Crystal, spec: &Spec) -> Result<Report<'ctx>> {
    ctx.check_cancelled()?;
    let memory = plan(original.sites().len(), spec)?;
    if original.periodic() != [true; 3] {
        return Err(invalid("symmetry.automatic", "requires bulk periodicity"));
    }
    let (settings, limits) = super::controls(&spec.policy)?;
    // Probe the complete maximum before search. Later concurrent parent charges
    // can still fail actual reservation; that failure remains atomic and safe.
    drop(Reservation::new(ctx, memory.required_bytes)?);
    let storage = Reservation::new(ctx, memory.retained_bytes)?;
    let workspace = ctx.reserve_memory(spec.workspace_bytes)?;
    let document = super::run(&workspace, original, settings, &limits, |selected| {
        convert::document(&workspace, selected, &spec.policy.into())
    })?;
    drop(workspace);
    ctx.check_cancelled()?;
    Ok(Report {
        document,
        memory,
        ctx,
        _storage: storage,
    })
}

fn count(value: usize) -> Result<u64> {
    u64::try_from(value).map_err(|_| failure("report index is outside the u64 wire domain"))
}

fn failure(message: &str) -> qemicore_common::QError {
    invalid("symmetry.automatic.report", message)
}
