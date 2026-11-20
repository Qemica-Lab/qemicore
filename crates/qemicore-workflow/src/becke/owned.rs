//! Independently funded output for the existing native fuzzy-cell partition.
use super::{BasisSet, BeckeBlock, Ctx, GridSettings, Matrix, Molecule, Result};

/// A native charge/population/spin record with independent output ownership.
/// Not cloneable: copying the record requires a separate storage allowance.
#[derive(Debug)]
pub struct Owned {
    value: BeckeBlock,
    memory: Ctx,
}

impl Owned {
    /// Borrow the record without releasing storage funding.
    pub fn value(&self) -> &BeckeBlock {
        &self.value
    }

    /// Transfer the record and its independent funding to an enclosing result.
    pub fn into_parts(self) -> (BeckeBlock, Ctx) {
        (self.value, self.memory)
    }

    /// Explicitly return responsibility for the record's storage to the caller.
    pub fn into_value(self) -> BeckeBlock {
        self.value
    }
}

/// Three atomic vectors, with double collection capacity and document headroom.
/// The same quote applies to spin and spin-free results.
///
/// # Errors
/// Refuses sizes beyond the addressable allocation range.
pub fn output_bytes(atoms: usize) -> Result<u64> {
    u64::try_from(atoms)
        .ok()
        .and_then(|n| n.checked_mul(48))
        .and_then(|n| n.checked_add(4096))
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| super::numeric("Becke output size overflow"))
}

/// Full temporary quadrature/table peak plus independently retained output.
/// Inputs remain caller-funded; valid geometry motion does not change the quote.
///
/// # Errors
/// Refuses invalid grid controls and checked-size overflow.
pub fn workspace_bytes(atoms: usize, functions: usize, grid: GridSettings) -> Result<u64> {
    super::workspace_bytes(atoms, functions, grid)?
        .checked_add(output_bytes(atoms)?)
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| super::numeric("Becke owned workspace size overflow"))
}

/// Fully admitted native partition, retaining only output funding on return.
/// Temporary and output owners are siblings, so the output does not pin the
/// complete grid workspace. Numerical definitions and reduction order are the
/// same as [`super::charges`]; no SCF, normalization or model change is added.
///
/// # Errors
/// Propagates the native producer's validation, numerical and resource errors,
/// including cancellation from stage-entry or stage-exit callbacks.
pub fn charges(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    spins: Option<(&Matrix<f64>, &Matrix<f64>)>,
    grid: GridSettings,
) -> Result<Owned> {
    ctx.check_cancelled()?;
    let memory = ctx.reserve_memory(output_bytes(mol.len())?)?;
    let work = ctx.reserve_memory(super::workspace_bytes(
        mol.len(),
        basis.n_functions(),
        grid,
    )?)?;
    let value = super::charges(&work, mol, basis, density, spins, grid)?;
    ctx.check_cancelled()?;
    drop(work);
    Ok(Owned { value, memory })
}

#[cfg(test)]
mod tests;
