//! Ordinary localized descriptors retain funding through outer consumers.
use qemicore_basis::BasisSet;
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, LocalizedBlock},
    },
};
use qemicore_mol::Molecule;
use qemicore_props::localize::{Scheme, owned};
use qemicore_tensor::dense::Matrix;

#[cfg(test)]
mod tests;

fn invalid() -> QError {
    QError::InvalidInput {
        field: "task.localize".into(),
        message: "localization output/peak size overflow".into(),
    }
}

pub(crate) fn output_bytes(occupied: usize, atoms: usize) -> Result<u64> {
    let a = u64::try_from(atoms).map_err(|_| invalid())?;
    let o = u64::try_from(occupied).map_err(|_| invalid())?;
    a.checked_mul(16)
        .and_then(|v| v.checked_add(128))
        .and_then(|v| v.checked_mul(o))
        .and_then(|v| v.checked_add(4096))
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(invalid)
}

pub(crate) fn workspace_bytes(ctx: &Ctx, mol: &Molecule, basis: &BasisSet) -> Result<u64> {
    let work = owned::workspace_bytes(ctx, mol, basis)?;
    let occupied = mol.occupation()?.alpha;
    // An empty occupied space is a valid zero-electron SCF reference but an
    // optional scientific localization refusal. Price a minimum native output
    // without making the plan require a fit that the legacy producer refuses.
    let native = owned::output_bytes(basis.n_functions(), occupied.max(1), mol.len())?;
    work.checked_add(native)
        .and_then(|v| v.checked_add(output_bytes(occupied, mol.len()).ok()?.checked_mul(2)?))
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(invalid)
}

pub(crate) fn analyze(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    coefficients: &Matrix<f64>,
    occupied: usize,
    scheme: Scheme,
) -> Result<(Option<LocalizedBlock>, Option<Ctx>)> {
    ctx.check_cancelled()?;
    let memory = ctx.reserve_memory(output_bytes(occupied, mol.len())?)?;
    let stage = ctx.stage("properties/localization-record");
    let result = (|| {
        stage.check_cancelled()?;
        let local = owned::localize(stage.ctx(), mol, basis, coefficients, occupied, scheme)?;
        Ok(crate::execute::localized_block(local.value()))
    })();
    drop(stage);
    ctx.check_cancelled()?;
    match result {
        Ok(block) => Ok((Some(block), Some(memory))),
        Err(error @ (QError::MemoryExceeded { .. } | QError::Cancelled { .. })) => Err(error),
        Err(_) => Ok((None, None)),
    }
}

/// Shared existing descriptor conventions; not occupied-frame replay.
pub(crate) fn valid(block: &LocalizedBlock, occupied: usize, atoms: usize, scheme: &str) -> bool {
    block.scheme == scheme
        && occupied > 0
        && block.orbitals.len() == occupied
        && (1..=500).contains(&block.sweeps)
        && block.functional_before.is_finite()
        && block.functional_after.is_finite()
        && block.functional_before >= 0.
        && block.functional_after >= 0.
        && block.functional_after + 1e-8 * (1. + block.functional_before.abs())
            >= block.functional_before
        && block.orbitals.iter().all(|o| {
            o.centroid_bohr.iter().all(|v| v.is_finite())
                && o.spread_bohr2.is_finite()
                && o.populations.len() == atoms
                && o.populations.iter().all(|v| v.is_finite())
                && (qemicore_tensor::reduce::sum(&o.populations) - 1.).abs() <= 1e-7
        })
}

pub(crate) fn is_current(hit: &CalcResult, spec: &JobSpec) -> bool {
    if crate::interaction::requested(spec) {
        return true;
    }
    let block = hit.props.as_ref().and_then(|p| p.localized.as_ref());
    let Some(name) = spec.task.localize.as_deref() else {
        return block.is_none();
    };
    let Ok(scheme) = Scheme::parse(name) else {
        return false;
    };
    crate::settings::molecule_of(spec).is_ok_and(|mol| {
        mol.occupation().is_ok_and(|occupation| {
            block.is_some_and(|b| valid(b, occupation.alpha, mol.len(), scheme.name()))
        })
    })
}
