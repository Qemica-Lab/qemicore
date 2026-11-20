//! Parent-funded population analysis, including retained output storage.
//!
//! These opt-in APIs borrow caller-funded inputs. Their conservative allowance
//! stays charged until the result is dropped or explicitly handed to the caller;
//! it bounds the known numerical buffers, not allocator overhead or process RSS.
//! The legacy functions and workflow result lifetimes are not migrated here.

use super::{BasisSet, Ctx, Matrix, Molecule, Populations, Result};

#[cfg(test)]
mod tests;

/// The contraction whose numerical storage is being quoted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scheme {
    /// Total-density Mulliken populations and charges.
    Mulliken,
    /// Symmetrically orthogonalized total-density populations and charges.
    Lowdin,
    /// Signed alpha-minus-beta Mulliken populations.
    Spin,
}

/// A population result retaining its parent-funded computation/output allowance.
///
/// Deliberately not `Clone`: duplicated vectors need a separate admission.
#[derive(Debug)]
pub struct Owned<T> {
    value: T,
    // Declaration order keeps storage alive no longer than its reservation.
    _memory: Ctx,
}

impl<T> Owned<T> {
    /// Borrow the result without releasing its funding.
    pub fn value(&self) -> &T {
        &self.value
    }

    /// Transfer the result to caller-owned storage and release this allowance.
    pub fn into_value(self) -> T {
        self.value
    }
}

/// Conservative deterministic byte allowance for one owned computation/result.
///
/// Löwdin allows four square f64 buffers: the Jacobi/QL solve and sorting need
/// at most three, as does the root construction; contraction needs only two.
/// Eight scalar/index vectors cover eigensolver values, sorting (including its
/// temporary storage), and gross populations. Four atom vectors cover both
/// outputs including collection growth. The fixed 4096 bytes provide headroom
/// for small bookkeeping; borrowed inputs are excluded. Mulliken and spin need
/// no square scratch. The full allowance remains held with returned data.
///
/// # Errors
/// Refuses empty/overflowing AO layouts, invalid atom ownership and byte counts
/// exceeding the addressable allocation range. Does not validate matrix inputs.
pub fn workspace_bytes(scheme: Scheme, basis: &BasisSet, mol: &Molecule) -> Result<u64> {
    let n = super::function_count(basis)?;
    if basis.shells.iter().any(|shell| shell.atom >= mol.len()) {
        return Err(super::numeric("basis shell has invalid atom ownership"));
    }
    let overflow = || super::numeric("population workspace size overflow");
    let square = if scheme == Scheme::Lowdin {
        n.checked_mul(n)
            .and_then(|v| v.checked_mul(32))
            .ok_or_else(overflow)?
    } else {
        0
    };
    let bytes = n
        .checked_mul(64)
        .and_then(|v| mol.len().checked_mul(32).and_then(|a| v.checked_add(a)))
        .and_then(|v| v.checked_add(square))
        .and_then(|v| v.checked_add(4096))
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(overflow)?;
    u64::try_from(bytes).map_err(|_| overflow())
}

fn admitted(ctx: &Ctx, scheme: Scheme, basis: &BasisSet, mol: &Molecule) -> Result<Ctx> {
    ctx.check_cancelled()?;
    ctx.child("population")
        .reserve_memory(workspace_bytes(scheme, basis, mol)?)
}

/// Mulliken populations and charges with funded temporary and retained storage.
///
/// # Errors
/// Propagates input/arithmetic errors, cancellation and insufficient capacity.
pub fn mulliken(
    ctx: &Ctx,
    density: &Matrix<f64>,
    overlap: &Matrix<f64>,
    basis: &BasisSet,
    mol: &Molecule,
) -> Result<Owned<Populations>> {
    let work = admitted(ctx, Scheme::Mulliken, basis, mol)?;
    let value = {
        let _stage = work.stage("mulliken");
        work.check_cancelled()?;
        super::mulliken_impl(Some(&work), density, overlap, basis, mol)?
    };
    work.check_cancelled()?;
    Ok(Owned {
        value,
        _memory: work,
    })
}

/// Löwdin populations and charges with funded eigensolver/product/output storage.
///
/// # Errors
/// Propagates input/eigensolver/arithmetic errors, cancellation and capacity errors.
pub fn lowdin(
    ctx: &Ctx,
    density: &Matrix<f64>,
    overlap: &Matrix<f64>,
    basis: &BasisSet,
    mol: &Molecule,
) -> Result<Owned<Populations>> {
    let work = admitted(ctx, Scheme::Lowdin, basis, mol)?;
    let value = {
        let _stage = work.stage("lowdin");
        super::lowdin(&work, density, overlap, basis, mol)?
    };
    work.check_cancelled()?;
    Ok(Owned {
        value,
        _memory: work,
    })
}

/// Signed spin populations with funded temporary and retained storage.
///
/// # Errors
/// Propagates input/arithmetic errors, cancellation and insufficient capacity.
pub fn spin_populations(
    ctx: &Ctx,
    alpha: &Matrix<f64>,
    beta: &Matrix<f64>,
    overlap: &Matrix<f64>,
    basis: &BasisSet,
    mol: &Molecule,
) -> Result<Owned<Vec<f64>>> {
    let work = admitted(ctx, Scheme::Spin, basis, mol)?;
    let value = {
        let _stage = work.stage("spin");
        work.check_cancelled()?;
        super::spin_impl(Some(&work), alpha, beta, overlap, basis, mol)?
    };
    work.check_cancelled()?;
    Ok(Owned {
        value,
        _memory: work,
    })
}
