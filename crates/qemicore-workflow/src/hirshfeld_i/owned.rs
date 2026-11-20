//! Native ionic-population records retaining independent output funding.
use super::{
    BasisSet, Ctx, GridSettings, HirshfeldIBlock, HirshfeldISpec, Matrix, Molecule, Result,
};
use qemicore_common::schema::hirshfeld_i::IonicReference;

/// Charges, populations and ionic metadata with a retained parent-funded owner.
/// Deliberately not cloneable: another output record needs another allowance.
#[derive(Debug)]
pub struct Owned {
    value: HirshfeldIBlock,
    memory: Ctx,
}

impl Owned {
    /// Borrow the complete result without releasing its funding.
    pub fn value(&self) -> &HirshfeldIBlock {
        &self.value
    }

    /// Transfer the result and its independent output owner together.
    pub fn into_parts(self) -> (HirshfeldIBlock, Ctx) {
        (self.value, self.memory)
    }

    /// Explicitly return storage responsibility to the caller.
    pub fn into_value(self) -> HirshfeldIBlock {
        self.value
    }
}

/// Three atom vectors and up to five ionic records per atom, each allowing
/// doubled collection capacity, plus the basis label and fixed record headroom.
/// The reference bound deliberately counts repeated elements separately.
///
/// # Errors
/// Refuses unaddressable output sizes and checked-arithmetic overflow.
pub fn output_bytes(atoms: usize, basis_label_bytes: usize) -> Result<u64> {
    let reference = u64::try_from(size_of::<IonicReference>()).map_err(|_| overflow())?;
    u64::try_from(atoms)
        .ok()
        .and_then(|n| reference.checked_mul(10)?.checked_add(48)?.checked_mul(n))
        .and_then(|n| n.checked_add(u64::try_from(basis_label_bytes).ok()?.checked_mul(2)?))
        .and_then(|n| n.checked_add(4096))
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(overflow)
}

/// Complete native preparation/grid/ionic peak plus retained output storage.
/// Inputs remain caller-funded. No ionic SCF or quadrature is performed.
///
/// # Errors
/// Propagates native preparation/domain, memory and cancellation failures and
/// refuses output-size overflow.
pub fn workspace_bytes(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    grid: GridSettings,
) -> Result<u64> {
    super::workspace_bytes(ctx, mol, basis, grid)?
        .checked_add(output_bytes(mol.len(), basis.name.len())?)
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(overflow)
}

/// Existing native integer-ion partition with independent result ownership.
/// Preparation and numerical scratch are released on return. The last complete
/// record remains owned even at a cycle limit; no convergence flag is changed.
/// Atomic conventions, lazy reference requests and reduction order are unchanged.
///
/// # Errors
/// Propagates the native producer's scientific/resource errors, including late
/// cancellation; no partial result is returned on error.
pub fn charges(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    grid: GridSettings,
    spec: HirshfeldISpec,
) -> Result<Owned> {
    ctx.check_cancelled()?;
    let memory = ctx.reserve_memory(output_bytes(mol.len(), basis.name.len())?)?;
    let value = super::charges(ctx, mol, basis, density, grid, spec)?;
    ctx.check_cancelled()?;
    Ok(Owned { value, memory })
}

fn overflow() -> qemicore_common::QError {
    super::numeric("ionic output storage size overflow")
}

#[cfg(test)]
mod tests;
