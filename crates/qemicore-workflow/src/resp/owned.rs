//! Ordinary complete RESP records retain funding independently of fit scratch.
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{job::TaskSpec, result::RespResult},
};
use qemicore_mol::Molecule;
use qemicore_props::esp::resp::workspace;

/// 1-MiB conformer text, two bounded mapped settings copies (<=16384 sites),
/// both charge stages, 64 conformer summaries, or <=32640 topology bonds.
/// Includes doubled vector capacity, labels and fixed record headroom.
/// Input documents, surfaces, matrices and serialization scratch are additional.
pub(crate) const OUTPUT_BYTES: u64 = 8 << 20;

pub(crate) fn requested(task: &TaskSpec) -> bool {
    task.resp.is_some()
        || task.resp_topology.is_some()
        || task.resp_import.is_some()
        || task.resp_ensemble.is_some()
        || task
            .charges
            .as_deref()
            .is_some_and(|s| s.trim().eq_ignore_ascii_case("resp-two-stage"))
}

/// Existing peak, excluding output ownership and additional SCF work.
pub(crate) fn workspace_bytes(
    ctx: &Ctx,
    mol: &Molecule,
    functions: usize,
    task: &TaskSpec,
) -> Result<u64> {
    workspace::sample_bytes(mol.len())?;
    if !(1..=4096).contains(&functions) {
        return Err(super::invalid("RESP requires 1–4096 AO functions"));
    }
    let topology = if task.resp_topology.is_some() {
        (1 << 20) + 64 * (mol.len() as u64).pow(2)
    } else {
        0
    };
    if let Some(ensemble) = &task.resp_ensemble {
        if ensemble.conformers.len() >= 64
            || ensemble.weights.len() != ensemble.conformers.len() + 1
        {
            return Err(super::invalid(
                "RESP requires 1–64 conformers with matching weights",
            ));
        }
        let native = match super::mapped::workspace(ctx, task, mol)? {
            Some(bytes) => bytes,
            None => workspace::shared_density_bytes(mol.len(), ensemble.weights.len())?,
        };
        native
            .max(topology)
            .checked_add(super::ensemble::retained_bytes(
                functions,
                ensemble.conformers.len(),
            ))
            .ok_or_else(|| super::invalid("RESP workspace overflow"))
    } else {
        Ok(workspace::density_bytes(mol.len())?.max(topology))
    }
}

pub(crate) fn analyze(
    ctx: &Ctx,
    mol: &Molecule,
    functions: usize,
    task: &TaskSpec,
    calculate: impl FnOnce(&Ctx) -> RespResult,
) -> Result<(RespResult, Option<Ctx>)> {
    ctx.check_cancelled()?;
    let native = match workspace_bytes(ctx, mol, functions, task) {
        Ok(bytes) => bytes,
        Err(error @ (QError::Cancelled { .. } | QError::MemoryExceeded { .. })) => {
            return Err(error);
        }
        Err(error) => return Ok((RespResult::Unavailable { error }, None)),
    };
    let peak = native
        .checked_add(OUTPUT_BYTES)
        .ok_or_else(|| super::invalid("RESP owned workspace overflow"))?;
    ctx.memory().check(peak)?;
    let memory = ctx.reserve_memory(OUTPUT_BYTES)?;
    let stage = ctx.stage("properties/resp-owned");
    stage.check_cancelled()?;
    let result = calculate(stage.ctx());
    drop(stage);
    ctx.check_cancelled()?;
    match result {
        RespResult::Unavailable {
            error: error @ (QError::Cancelled { .. } | QError::MemoryExceeded { .. }),
        } => Err(error),
        RespResult::Unavailable { .. } => Ok((result, None)),
        RespResult::Computed { .. } | RespResult::ComputedMapped { .. } => {
            Ok((result, Some(memory)))
        }
    }
}

#[cfg(test)]
mod tests;
