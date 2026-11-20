//! Native compact moments with parent-funded temporary and retained storage.
use super::{BasisSet, Ctx, Matrix, Molecule, Multipole, Point, Result};
use qemicore_ints::MdEngine;
use qemicore_tensor::{operator, reduce};

#[cfg(test)]
mod tests;

/// A non-cloneable native moment retaining its full computation allowance.
#[derive(Debug)]
pub struct Owned {
    value: Multipole,
    _memory: Ctx,
}

impl Owned {
    /// Borrow without releasing the output's funding.
    pub fn value(&self) -> &Multipole {
        &self.value
    }

    /// Explicitly transfer storage responsibility to the caller.
    pub fn into_value(self) -> Multipole {
        self.value
    }
}

/// Complete native matrix/kernel, translated-copy, reduction and output bound.
///
/// The raw/projected vectors and growing output collection coexist; 64 bytes
/// per component cover that overlap. Inputs are borrowed and additional. The
/// full allowance remains retained with the returned value, not just its vector.
/// This bounds known buffers, not allocator overhead or process RSS.
///
/// # Errors
/// Refuses invalid rank, native basis/molecule data, size overflow or cancellation.
pub fn workspace_bytes(ctx: &Ctx, mol: &Molecule, basis: &BasisSet, rank: u8) -> Result<u64> {
    ctx.check_cancelled()?;
    if !(1..=qemicore_ints::MAX_CARTESIAN_MOMENT_RANK).contains(&rank) {
        return Err(super::invalid("rank", "expected a rank from 1 through 12"));
    }
    crate::moment_validation::basis(ctx, mol, basis)?;
    let (n, copies) = super::validate_basis(ctx, basis, mol.len())?;
    let matrix = operator::matrix_bytes::<f64>(n)?;
    let native = MdEngine::moment_workspace_bytes(ctx, basis)?;
    let atom_bytes = u64::try_from(size_of_val(mol.atoms.as_slice())).map_err(|_| overflow())?;
    let partials = u64::try_from(mol.len().div_ceil(reduce::TILE)).map_err(|_| overflow())?;
    [
        copies,
        atom_bytes,
        partials.checked_mul(16).ok_or_else(overflow)?,
        matrix / reduce::TILE as u64,
        16_384,
        64 * u64::try_from(super::component_count(rank)).map_err(|_| overflow())?,
        4096,
    ]
    .into_iter()
    .try_fold(native, |bytes, extra| {
        bytes.checked_add(extra).ok_or_else(overflow)
    })
    .and_then(|bytes| {
        isize::try_from(bytes)
            .map(|_| bytes)
            .map_err(|_| overflow())
    })
}

/// Native McMurchie–Davidson compact moment, with explicit origin in bohr.
/// Arithmetic, component order and projection are the legacy implementation's.
///
/// # Errors
/// Propagates input/numerical failures, exhausted capacity and cancellation.
pub fn native(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    rank: u8,
    origin: Point,
) -> Result<Owned> {
    let work = ctx
        .child("multipole-owned")
        .reserve_memory(workspace_bytes(ctx, mol, basis, rank)?)?;
    let value = {
        let _stage = work.stage(&format!("rank-{rank}"));
        work.check_cancelled()?;
        super::multipole(&work, &MdEngine, mol, basis, density, rank, origin)?
    };
    work.check_cancelled()?;
    Ok(Owned {
        value,
        _memory: work,
    })
}

fn overflow() -> qemicore_common::QError {
    super::invalid("workspace", "native compact-moment workspace size overflow")
}
