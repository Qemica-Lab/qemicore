//! Molecular basin records with independent output funding.
use super::{BaderBlock, BaderSpec, BasisSet, Ctx, Matrix, Molecule, QError, Result};
use qemicore_common::schema::{
    bader::{BaderBasin, BaderResult},
    bader_convergence::{BaderConvergenceRound, BaderConvergenceSpec},
};

/// A complete fixed-grid or refined record and its non-cloneable storage owner.
#[derive(Debug)]
pub struct Owned {
    value: BaderBlock,
    memory: Ctx,
}

impl Owned {
    pub(super) fn from_parts(value: BaderBlock, memory: Ctx) -> Self {
        Self { value, memory }
    }
    /// Borrow the record while retaining its funding.
    pub fn value(&self) -> &BaderBlock {
        &self.value
    }

    /// Transfer the record and its independent output owner together.
    pub fn into_parts(self) -> (BaderBlock, Ctx) {
        (self.value, self.memory)
    }

    /// Explicitly hand storage responsibility back to the caller.
    pub fn into_value(self) -> BaderBlock {
        self.value
    }
}

/// Complete output bound: all 4096 possible basin records/assignment strings,
/// two optional atom vectors, full four-corner history and fixed metadata.
/// Collections allow doubled capacity. Zero rounds means fixed-grid output;
/// refinement accepts at most eight rounds. Inputs remain caller-funded.
///
/// # Errors
/// Refuses atom/round counts outside the native domain or size overflow.
pub fn output_bytes(atoms: usize, rounds: usize) -> Result<u64> {
    if !(1..=super::MAX_ATOMS).contains(&atoms) || rounds > 8 {
        return Err(super::invalid(
            "Bader output dimensions outside native domain",
        ));
    }
    let atom_bytes = atoms.checked_mul(64);
    atom_bytes
        .and_then(|n| {
            (size_of::<BaderConvergenceRound>() + 4 * n)
                .checked_mul(2 * rounds)?
                .checked_add(n)
        })
        .and_then(|n| n.checked_add(2 * super::MAX_BASINS * (size_of::<BaderBasin>() + 32)))
        .and_then(|n| n.checked_add(4096))
        .filter(|&n| isize::try_from(n).is_ok())
        .and_then(|n| u64::try_from(n).ok())
        .ok_or_else(|| super::invalid("Bader output size overflow"))
}

/// Existing complete native fixed/refined peak plus independent output storage.
/// This never relaxes the requested schedule to fit available memory.
///
/// # Errors
/// Propagates invalid geometry/controls, grid limits, overflow and cancellation.
pub fn workspace_bytes(
    ctx: &Ctx,
    mol: &Molecule,
    functions: usize,
    initial: BaderSpec,
    controls: Option<BaderConvergenceSpec>,
) -> Result<u64> {
    super::convergence::job_workspace_bytes(ctx, mol, functions, initial, controls)?
        .checked_add(output_bytes(
            mol.len(),
            controls.map_or(0, |c| c.max_rounds),
        )?)
        .ok_or_else(|| super::invalid("Bader owned peak overflow"))
}

/// Integrate supplied densities without changing the native basin or refinement
/// conventions. Temporary sampling/controller storage releases on return;
/// unresolved assignments and nonconverged complete histories remain owned.
///
/// # Errors
/// Propagates native scientific/resource errors and late cancellation.
pub fn charges(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    spins: Option<(&Matrix<f64>, &Matrix<f64>)>,
    initial: BaderSpec,
    controls: Option<BaderConvergenceSpec>,
) -> Result<Owned> {
    ctx.check_cancelled()?;
    ctx.memory().check(workspace_bytes(
        ctx,
        mol,
        basis.n_functions(),
        initial,
        controls,
    )?)?;
    let memory = ctx.reserve_memory(output_bytes(
        mol.len(),
        controls.map_or(0, |c| c.max_rounds),
    )?)?;
    let value = match controls {
        Some(controls) => {
            super::convergence::analyze_job(ctx, mol, basis, density, spins, initial, controls)?
        }
        None => super::charges(ctx, mol, basis, density, spins, initial)?,
    };
    ctx.check_cancelled()?;
    Ok(Owned { value, memory })
}

pub(crate) fn analyze(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    spins: Option<(&Matrix<f64>, &Matrix<f64>)>,
    initial: BaderSpec,
    controls: Option<BaderConvergenceSpec>,
) -> Result<(BaderResult, Option<Ctx>)> {
    let calculate = || {
        let _reference = ctx.reserve_memory(super::reference_bytes(basis.n_functions())?)?;
        charges(ctx, mol, basis, density, spins, initial, controls)
    };
    match calculate() {
        Ok(owned) => {
            let (data, memory) = owned.into_parts();
            Ok((
                BaderResult::Computed {
                    data: Box::new(data),
                },
                Some(memory),
            ))
        }
        Err(error @ (QError::Cancelled { .. } | QError::MemoryExceeded { .. })) => Err(error),
        Err(error) => Ok((BaderResult::Unavailable { error }, None)),
    }
}

#[cfg(test)]
mod tests;
