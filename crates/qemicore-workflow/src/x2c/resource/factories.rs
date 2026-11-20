//! Additional native physical scenarios over finalized X2C logical rows.
use super::invalid;
use crate::{resource_factory, resource_factory_optimization as shared};
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        job::{EncodingSpec, JobSpec},
        parallel_factory::Controls,
        result::CalcResult,
    },
};

// Three fixed parallel reports, eight profiles each, plus scratch and strings.
const PARALLEL_BYTES: u64 = 64 << 10;

pub(super) fn requested(s: &JobSpec) -> bool {
    shared::any_requested(s)
        || s.task
            .encoding
            .as_ref()
            .is_some_and(|e| e.parallel_factory.is_some())
}
pub(super) fn canonical(e: &mut EncodingSpec) -> Result<()> {
    e.parallel_factory = e
        .parallel_factory
        .map(resource_factory::resolve)
        .transpose()?
        .map(Controls::spec);
    e.factory_optimization = e.factory_optimization.map(shared::canonical).transpose()?;
    e.heterogeneous_optimization = e
        .heterogeneous_optimization
        .map(shared::heterogeneous::canonical)
        .transpose()?;
    Ok(())
}
fn parallel(s: &JobSpec) -> u64 {
    if s.task
        .encoding
        .as_ref()
        .is_some_and(|e| e.parallel_factory.is_some())
    {
        PARALLEL_BYTES
    } else {
        0
    }
}
pub(super) fn payload(s: &JobSpec) -> Result<u64> {
    shared::scenario_payload(s)?
        .checked_add(parallel(s))
        .ok_or_else(|| invalid("task.encoding", "factory payload overflow"))
}
pub(super) fn workspace(s: &JobSpec) -> Result<u64> {
    shared::scenario_workspace(s)?
        .checked_add(parallel(s))
        .ok_or_else(|| invalid("task.encoding", "factory workspace overflow"))
}

/// Scenarios are attached after the logical rows are final, so they cost the
/// row that is reported; the serial `factory` scenario of each row is kept.
pub(super) fn finish(ctx: &Ctx, s: &JobSpec, result: &mut CalcResult) -> Result<()> {
    if !requested(s) {
        return Ok(());
    }
    let stage = ctx.stage("x2c/resource/factories");
    ctx.check_cancelled()?;
    let work = ctx.reserve_memory(workspace(s)?)?;
    let resource = result
        .resource
        .as_mut()
        .ok_or_else(|| invalid("task.encoding", "missing finalized X2C workload"))?;
    let e = s.task.encoding.as_ref().expect("canonical factory request");
    resource_factory::attach(
        &work,
        &mut resource.encodings,
        e.parallel_factory
            .map(resource_factory::resolve)
            .transpose()?,
    )?;
    let _owners = shared::attach(&work, s, &mut resource.encodings)?;
    ctx.child("x2c/resource/factories-publish")
        .progress(None, None, None);
    ctx.check_cancelled()?;
    drop(stage);
    ctx.check_cancelled()
}
