//! Simultaneous preparation, lazy ionic references and quadrature ownership.
use super::{
    BasisSet, Ctx, GridSettings, Molecule, Result, Workspace, atomic, core, field, invalid,
};
use qemicore_dft::basis_eval;
use qemicore_tensor::workspace::Reservation;
use std::collections::BTreeMap;

pub(super) struct Prepared<'a> {
    // Plans and any moved-out reference bases remain funded until execution
    // finishes. Drop unused plans before releasing the preparation owner.
    pub plans: BTreeMap<(u32, u32), atomic::Plan>,
    pub execution: Workspace,
    storage: Reservation<'a>,
}

impl Prepared<'_> {
    pub(super) fn total(&self) -> Result<u64> {
        add(self.storage.bytes(), self.execution.total)
    }
}

/// Integer populations `Z - 2 ..= Z + 2`, capped at the end of the ionic
/// reference sequence ([`atomic::MAX_ELECTRONS`], krypton's 36).
pub(super) fn range(z: u32) -> [u32; 2] {
    [
        z.saturating_sub(2),
        z.saturating_add(2).min(atomic::MAX_ELECTRONS),
    ]
}

pub(super) fn prepare<'a>(
    ctx: &'a Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    grid: GridSettings,
) -> Result<Prepared<'a>> {
    let (elements, points) = validate(ctx, mol, grid)?;
    let count = elements
        .iter()
        .enumerate()
        .try_fold(0usize, |sum, (z, &present)| {
            if !present {
                return Ok(sum);
            }
            let [low, high] = range(u32::try_from(z).map_err(|_| overflow())?);
            sum.checked_add(usize::try_from(high - low + 1).map_err(|_| overflow())?)
                .ok_or_else(overflow)
        })?;
    // Expected molecular basis and all possible one-centre ionic bases coexist
    // conservatively; full-table parsing is sequential, not once per live plan.
    let centres = mol.len().checked_add(count).ok_or_else(overflow)?;
    let bytes = add(
        BasisSet::build_workspace_bytes(ctx, &basis.name, centres)?,
        product(&[number(count)?.checked_add(1).ok_or_else(overflow)?, 4096])?,
    )?;
    let storage = Reservation::new(ctx, bytes)?;
    let stage = ctx.stage("hirshfeld-i/prepare");
    stage.ctx().check_cancelled()?;
    let expected = BasisSet::build(&basis.name, mol)?;
    if expected.shells != basis.shells {
        return Err(invalid(
            "requires an unchanged embedded molecular basis so atomic references share its definition",
        ));
    }
    drop(expected);
    let mut plans = BTreeMap::new();
    let mut atomic_peak = 0;
    let mut angular = 0;
    for (z, present) in elements.into_iter().enumerate() {
        if !present {
            continue;
        }
        let z = u32::try_from(z).map_err(|_| overflow())?;
        let [low, high] = range(z);
        for electrons in low..=high {
            stage.ctx().check_cancelled()?;
            let plan = atomic::Plan::new(stage.ctx(), z, electrons, &basis.name)?;
            let n = number(plan.basis().n_functions())?;
            atomic_peak = atomic_peak.max(plan.workspace_bytes());
            angular = add(angular, product(&[8, n, n])?)?;
            plans.insert((z, electrons), plan);
        }
    }
    let own = add(grid_bytes(mol.len(), points, grid)?, angular)?;
    let core = core::workspace_bytes(mol.len(), points)?;
    // The field evaluator reserves a single row. Gaussian shell components and
    // pure transforms also coexist; the one-point sampler quote bounds them.
    let field = add(
        field::workspace_bytes::<f64>(basis.n_functions())?,
        basis_eval::workspace_bytes(stage.ctx(), basis, 1, false)?,
    )?;
    let total = add(add(own, core)?, add(atomic_peak, field)?)?;
    let prepared = Prepared {
        plans,
        execution: Workspace {
            total,
            core,
            atomic: atomic_peak,
            field,
            points,
        },
        storage,
    };
    prepared.total()?;
    stage.ctx().check_cancelled()?;
    drop(stage);
    ctx.check_cancelled()?;
    Ok(prepared)
}

fn validate(ctx: &Ctx, mol: &Molecule, grid: GridSettings) -> Result<([bool; 37], usize)> {
    ctx.check_cancelled()?;
    mol.validate()?;
    crate::becke::validate_grid(grid)?;
    if mol.is_empty() || mol.len() > super::MAX_ATOMS {
        return Err(invalid("requires 1..128 atoms"));
    }
    let points = grid.max_points(mol.len())?;
    if points > super::MAX_POINTS {
        return Err(invalid("unpruned grid bound exceeds 2097152 points"));
    }
    let mut elements = [false; 37];
    for atom in &mol.atoms {
        ctx.check_cancelled()?;
        // The initial population is Z, so Z must lie in the ionic reference
        // range ending at 36. This does not widen embedded basis coverage.
        let slot = usize::try_from(atom.z)
            .ok()
            .and_then(|z| elements.get_mut(z))
            .filter(|_| atom.z > 0)
            .ok_or_else(|| invalid("initial populations must fit the integer reference range"))?;
        *slot = true;
    }
    Ok((elements, points))
}

fn grid_bytes(atoms: usize, points: usize, grid: GridSettings) -> Result<u64> {
    let n = number(atoms)?;
    let p = number(points)?;
    let degree = u64::from(grid.angular_degree.max(5));
    let angular = product(&[degree / 2 + 1, degree + 1])?;
    [
        product(&[128, p])?, // growing grid arrays, molecular density and capacity slack
        product(&[48, n, p])?, // five cached ionic samples and squared distances per atom
        product(&[160, angular])?, // pruned angular rules and construction scratch
        product(&[16, n, n])?, // Becke pair matrices
        product(&[1024, n])?, // centres, partition/radial sampling scratch, map/result headers
        product(&[32, number(grid.radial)?])?,
        1 << 20,
    ]
    .into_iter()
    .try_fold(0, add)
}

fn number(n: usize) -> Result<u64> {
    u64::try_from(n).map_err(|_| overflow())
}
fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(overflow)
}
fn product(values: &[u64]) -> Result<u64> {
    values
        .iter()
        .try_fold(1_u64, |a, &b| a.checked_mul(b).ok_or_else(overflow))
}
fn overflow() -> qemicore_common::QError {
    invalid("whole ionic workspace size overflow")
}

#[cfg(test)]
mod tests;
