//! Parent-funded native charge fits with an explicit retained-output lifetime.
use super::{BasisSet, Ctx, Esp, Matrix, Molecule, Result, Scheme};

#[cfg(test)]
mod tests;

/// A fitted charge vector retaining the complete computation allowance.
#[derive(Debug)]
pub struct Owned {
    value: Esp,
    _memory: Ctx,
}

impl Owned {
    /// Borrow the fit without releasing its admission.
    pub fn value(&self) -> &Esp {
        &self.value
    }

    /// Transfer storage responsibility explicitly to the caller.
    pub fn into_value(self) -> Esp {
        self.value
    }
}

/// Fit with the existing native surface, equations and numerical ordering.
///
/// The complete [`super::workspace_bytes`] allowance is charged to the parent
/// before fitting and retained with the result. Caller input storage and any
/// separately converted result document are additional. The domain remains
/// l<=6, 4096 AO functions and 1–256 atoms; this is not a process-RSS bound.
///
/// # Errors
/// Propagates input/scientific failures, memory exhaustion and cancellation,
/// including cancellation at the final progress callback.
pub fn fit(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    scheme: Scheme,
) -> Result<Owned> {
    ctx.check_cancelled()?;
    super::surface::validate_molecule(mol)?;
    super::resp::validate_density(mol, basis, density)?;
    let memory = ctx
        .child("esp-owned")
        .reserve_memory(super::workspace_bytes(mol, scheme)?)?;
    let value = {
        let _stage = memory.stage(scheme.name());
        memory.check_cancelled()?;
        super::esp(&memory, mol, basis, density, scheme)?
    };
    memory.check_cancelled()?;
    Ok(Owned {
        value,
        _memory: memory,
    })
}
