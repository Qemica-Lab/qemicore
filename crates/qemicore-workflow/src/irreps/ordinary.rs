//! Ordinary alpha/beta label lifetime and structural cache freshness.
use super::{BasisSet, Ctx, GridSettings, Matrix, Molecule, QError, Result, owned};
use qemicore_common::schema::{
    job::JobSpec,
    result::{CalcResult, IrrepBlock},
};

fn invalid() -> QError {
    QError::InvalidInput {
        field: "task.irreps".into(),
        message: "orbital label storage overflow".into(),
    }
}

pub(crate) fn output_bytes(functions: usize) -> Result<u64> {
    owned::output_bytes(functions)?
        .checked_mul(2)
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(invalid)
}

/// Whole electronic detection and native label peak; wire output is additional.
pub(crate) fn workspace_bytes(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    grid: GridSettings,
) -> Result<u64> {
    let native = owned::workspace_bytes(ctx, mol, basis, grid)?;
    let detector = qemicore_mol::symmetry::electronic_workspace_bytes(mol.len())?;
    let symmetry = u64::try_from(mol.len())
        .ok()
        .and_then(|n| n.checked_mul(256))
        .and_then(|n| n.checked_add(4096))
        .ok_or_else(invalid)?;
    native
        .checked_add(detector)
        .and_then(|n| n.checked_add(symmetry))
        .and_then(|n| n.checked_add(output_bytes(basis.n_functions()).ok()?))
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(invalid)
}

pub(crate) fn analyze(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    c: &Matrix<f64>,
    beta: Option<&Matrix<f64>>,
    grid: GridSettings,
) -> Result<(Option<IrrepBlock>, Option<Ctx>)> {
    ctx.check_cancelled()?;
    let workspace = workspace_bytes(ctx, mol, basis, grid)?;
    let output = output_bytes(basis.n_functions())?;
    ctx.memory()
        .check(workspace.checked_add(output).ok_or_else(invalid)?)?;
    let memory = ctx.reserve_memory(output)?;
    let stage = ctx.stage("properties/irreps-record");
    let result = (|| {
        stage.check_cancelled()?;
        let work = stage.ctx().reserve_memory(workspace)?;
        let symmetry = qemicore_mol::symmetry::detect_with_ctx(&work, mol)?;
        let alpha = owned::label(&work, mol, basis, c, &symmetry, grid)?;
        let beta = beta
            .map(|b| owned::label(&work, mol, basis, b, &symmetry, grid))
            .transpose()?;
        let deviation = beta.as_ref().map_or(alpha.value().deviation, |b| {
            alpha.value().deviation.max(b.value().deviation)
        });
        Ok(IrrepBlock {
            group: symmetry.abelian.label().into(),
            operations: symmetry
                .operations
                .iter()
                .map(|o| o.spec.symbol())
                .collect(),
            labels: alpha.value().labels.clone(),
            beta_labels: beta.as_ref().map(|b| b.value().labels.clone()),
            deviation,
        })
    })();
    drop(stage);
    ctx.check_cancelled()?;
    match result {
        Ok(block) => Ok((Some(block), Some(memory))),
        Err(e @ (QError::MemoryExceeded { .. } | QError::Cancelled { .. })) => Err(e),
        Err(_) => Ok((None, None)),
    }
}

pub(crate) fn is_current(hit: &CalcResult, spec: &JobSpec, functions: Option<usize>) -> bool {
    if crate::interaction::requested(spec) {
        return true;
    }
    let block = hit.props.as_ref().and_then(|p| p.irreps.as_ref());
    if !spec.task.irreps {
        return block.is_none();
    }
    let Some(block) = block else {
        return false;
    };
    let Some(group) = qemicore_mol::symmetry::ALL_POINT_GROUPS
        .into_iter()
        .find(|g| g.label() == block.group)
    else {
        return false;
    };
    let Some(functions) = functions else {
        return false;
    };
    let Ok(mol) = crate::settings::molecule_of(spec) else {
        return false;
    };
    let Ok(occupation) = mol.occupation() else {
        return false;
    };
    let Ok(flavour) = crate::execute::flavour_for(&spec.method.method, spec.mol.mult, &occupation)
    else {
        return false;
    };
    let allowed =
        |label: &String| label == "?" || group.irreps().iter().any(|ir| ir.label == label);
    let beta = flavour == crate::execute::Flavour::Uhf;
    block.deviation.is_finite() && block.deviation >= 0.
        && block.operations == group.operations().iter().map(|o| o.symbol()).collect::<Vec<_>>()
        // Overlap projection can retain fewer orbitals than the basis offers.
        // This is structural freshness, not reconstruction of that frame/rank.
        && !block.labels.is_empty() && (occupation.alpha..=functions).contains(&block.labels.len()) && block.labels.iter().all(allowed)
        && match (&block.beta_labels, beta) {
            (None, false) => true,
            (Some(labels), true) => labels.len() == block.labels.len() && labels.iter().all(allowed),
            _ => false,
        }
}
