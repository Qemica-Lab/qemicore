//! Parent-funded native automatic electric moments, preserving legacy arithmetic.
//!
//! Inputs remain caller-funded. The complete native matrix/kernel/copy allowance
//! stays charged through every contraction; returned rank-one through rank-four
//! tensors are fixed-size values. Generic-engine APIs remain available separately.
use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::MdEngine;
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

#[cfg(test)]
mod tests;

/// Common conservative peak for any one of the four native automatic moments.
///
/// Includes one native matrix/kernel allowance, rank-four translated molecular/
/// Gaussian copies and fixed bookkeeping. Lower ranks do not need those copies,
/// but share the quote so sequential diagnostics have one deterministic peak.
/// Borrowed inputs and other live workflow/property storage are additional.
///
/// # Errors
/// Refuses invalid native basis/molecule data, size overflow and cancellation.
pub fn workspace_bytes(ctx: &Ctx, mol: &Molecule, basis: &BasisSet) -> Result<u64> {
    crate::moment_validation::basis(ctx, mol, basis)?;
    let mut bytes = MdEngine::moment_workspace_bytes(ctx, basis)?;
    for size in [
        size_of_val(mol.atoms.as_slice()),
        size_of_val(basis.shells.as_slice()),
        basis.name.len(),
        4096,
    ] {
        bytes = add(bytes, size)?;
    }
    for shell in &basis.shells {
        ctx.check_cancelled()?;
        bytes = add(bytes, size_of_val(shell.exponents.as_slice()))?;
        bytes = add(bytes, size_of_val(shell.coefficients.as_slice()))?;
    }
    Ok(bytes)
}

fn add(bytes: u64, size: usize) -> Result<u64> {
    u64::try_from(size)
        .ok()
        .and_then(|size| bytes.checked_add(size))
        .filter(|&total| isize::try_from(total).is_ok())
        .ok_or_else(|| QError::InvalidInput {
            field: "props.native_moments.workspace".into(),
            message: "native moment workspace size overflow".into(),
        })
}

fn evaluate<T>(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    label: &str,
    compute: impl FnOnce(&Ctx) -> Result<T>,
) -> Result<T> {
    let work = ctx
        .child("native-moments")
        .reserve_memory(workspace_bytes(ctx, mol, basis)?)?;
    let result = {
        let _stage = work.stage(label);
        work.check_cancelled()?;
        compute(&work)?
    };
    work.check_cancelled()?;
    Ok(result)
}

/// Native dipole with complete matrix/kernel lifetime admission.
///
/// # Errors
/// Propagates validation, numerical, memory and cancellation failures.
pub fn dipole(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
) -> Result<crate::Dipole> {
    evaluate(ctx, mol, basis, "dipole", |work| {
        crate::dipole(work, &MdEngine, mol, basis, density)
    })
}

/// Native quadrupole with complete matrix/kernel lifetime admission.
///
/// # Errors
/// Propagates validation, numerical, memory and cancellation failures.
pub fn quadrupole(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
) -> Result<crate::Quadrupole> {
    evaluate(ctx, mol, basis, "quadrupole", |work| {
        crate::quadrupole(work, &MdEngine, mol, basis, density)
    })
}

/// Native octupole with complete matrix/kernel lifetime admission.
///
/// # Errors
/// Propagates validation, numerical, memory and cancellation failures.
pub fn octupole(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
) -> Result<crate::Octupole> {
    evaluate(ctx, mol, basis, "octupole", |work| {
        crate::octupole(work, &MdEngine, mol, basis, density)
    })
}

/// Native hexadecapole, including funded translated geometry/basis copies.
///
/// # Errors
/// Propagates validation, numerical, memory and cancellation failures.
pub fn hexadecapole(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
) -> Result<crate::Hexadecapole> {
    evaluate(ctx, mol, basis, "hexadecapole", |work| {
        crate::hexadecapole(work, &MdEngine, mol, basis, density)
    })
}
