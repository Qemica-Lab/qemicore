//! Owned complete wire copies and exact replay against trusted workload and
//! controls. No serialization, cache-source authentication or hardware claim.
//!
//! The wire record is a surface-code record: its controls store a threshold
//! and a prefactor, and its convention names odd distances. A selection made
//! under any other scheme is refused here as unsupported, because a record of
//! it would replay under a law that did not produce it.
use super::{CONVENTION, METHOD, Request, Selection, candidate_count};
use crate::QecScheme;
use qemicore_common::schema::{
    heterogeneous_factory::{Lane, LaneResources},
    parallel_factory::LevelProfile,
};
use qemicore_common::{Result, ctx::Ctx, schema::heterogeneous_optimization as wire};

mod compare;
mod conversion;

/// Immutable wire record with an exact parent-funded lifetime reservation.
#[derive(Debug)]
pub struct Owned {
    info: wire::Info,
    storage: Ctx,
}

impl Owned {
    /// Borrow for reporting. Caller-created copies/buffers need own admission.
    #[must_use]
    pub fn get(&self) -> &wire::Info {
        &self.info
    }

    /// Transfer without copying. Retain the returned owner for the full lifetime
    /// of the record; decoding, serialization and later clones cost extra.
    #[must_use]
    pub fn into_parts(self) -> (wire::Info, Ctx) {
        (self.info, self.storage)
    }
}

/// Full wire-copy envelope in addition to the live native selection. Bounded
/// by 4096 candidates, four lanes and eight profiles per lane.
/// # Errors
/// Refuses invalid native workload, noise, model, windows or caps, and a scheme
/// that is not the surface code.
pub fn workspace_bytes<S: QecScheme + Copy>(request: Request<S>) -> Result<u64> {
    conversion::controls(request)?;
    let n = candidate_count(request)? as u64;
    let profiles = u64::from(request.search.levels[1]) * size_of::<LevelProfile>() as u64;
    Ok(n * (size_of::<wire::Candidate>() as u64
        + u64::from(request.search.factories[1])
            * (size_of::<Lane>() as u64 + size_of::<LaneResources>() as u64 + profiles)
        + size_of::<usize>() as u64)
        + METHOD.len() as u64
        + CONVENTION.len() as u64
        + 4096)
}

/// Copy every candidate from an immutable native decision without recomputation.
/// # Errors
/// Propagates admission failures and cancellation; no partial record is returned.
/// A selection under a scheme other than the surface code is unsupported.
pub fn copy<S: QecScheme + Copy>(ctx: &Ctx, selection: &Selection<S>) -> Result<Owned> {
    ctx.check_cancelled()?;
    let controls = conversion::controls(selection.request())?;
    let storage = ctx.reserve_memory(workspace_bytes(selection.request())?)?;
    let mut candidates = Vec::with_capacity(selection.candidates().len());
    for row in selection.candidates() {
        stage(ctx, "heterogeneous-record-copy")?;
        candidates.push(conversion::candidate(row));
    }
    let mut frontier = Vec::with_capacity(selection.frontier().len());
    for &index in selection.frontier() {
        stage(ctx, "heterogeneous-record-frontier")?;
        frontier.push(index);
    }
    let info = wire::Info {
        method: METHOD.into(),
        controls,
        candidates,
        selected: selection.selected_index(),
        frontier,
        convention: CONVENTION.into(),
    };
    stage(ctx, "heterogeneous-record-publish")?;
    Ok(Owned { info, storage })
}

/// Check all fields against an already computed immutable native selection.
/// No search, serialization, record-sized allocation or tolerance is used.
/// The borrowed record and native selection require their existing owners.
/// # Errors
/// Propagates cancellation. A mismatch is false, never authorization to use cache.
/// A selection under a scheme other than the surface code is unsupported.
pub fn matches<S: QecScheme + Copy>(
    ctx: &Ctx,
    selection: &Selection<S>,
    record: &wire::Info,
) -> Result<bool> {
    ctx.check_cancelled()?;
    if !compare::header(ctx, selection.request(), record)?
        || record.selected != selection.selected_index()
        || record.frontier.len() != selection.frontier().len()
    {
        return Ok(false);
    }
    for (a, b) in selection.frontier().iter().zip(&record.frontier) {
        stage(ctx, "heterogeneous-record-compare-frontier")?;
        if a != b {
            return Ok(false);
        }
    }
    for (a, b) in selection.candidates().iter().zip(&record.candidates) {
        stage(ctx, "heterogeneous-record-compare-candidate")?;
        if !compare::candidate(a, b) {
            return Ok(false);
        }
    }
    stage(ctx, "heterogeneous-record-compare-publish")?;
    Ok(true)
}

/// Recompute the full declared family against trusted workload and controls and
/// compare every field. Recorded controls never drive native recomputation.
/// Additional peak is [`super::workspace_bytes`]; decoded record storage and
/// decoding buffers remain caller responsibilities. Header/shape mismatches
/// are rejected before a search or record-sized allocation.
/// # Errors
/// Propagates invalid trusted inputs, arithmetic, admission and cancellation
/// failures. Neither mismatch nor error authorizes accepting a cached result.
/// A request under a scheme other than the surface code is unsupported.
pub fn replay<S: QecScheme + Copy>(
    ctx: &Ctx,
    request: Request<S>,
    record: &wire::Info,
) -> Result<bool> {
    ctx.check_cancelled()?;
    if !compare::header(ctx, request, record)? {
        return Ok(false);
    }
    let expected = super::select(ctx, request)?;
    matches(ctx, &expected, record)
}

fn stage(ctx: &Ctx, name: &str) -> Result<()> {
    ctx.child(name).progress(None, None, None);
    ctx.check_cancelled()
}
