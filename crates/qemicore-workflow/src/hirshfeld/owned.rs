//! Native neutral-stockholder output ownership, separate from grid/SCF scratch.
use super::{BasisSet, Ctx, GridSettings, Hirshfeld, Matrix, Molecule, QError, Result};

/// Charge vectors retaining their independent parent-funded allowance.
/// Deliberately not cloneable: another set of vectors needs another admission.
#[derive(Debug)]
pub struct Owned {
    value: Hirshfeld,
    memory: Ctx,
}

impl Owned {
    /// Borrow the result without releasing its funding.
    pub fn value(&self) -> &Hirshfeld {
        &self.value
    }

    /// Transfer data and its independent output owner to an enclosing result.
    pub fn into_parts(self) -> (Hirshfeld, Ctx) {
        (self.value, self.memory)
    }

    /// Explicitly hand storage responsibility back to the caller.
    pub fn into_value(self) -> Hirshfeld {
        self.value
    }
}

/// Two charge vectors with twofold collection capacity and document headroom.
/// The same bound is used with and without CM5; no numerical workspace is held.
///
/// # Errors
/// Refuses sizes outside the addressable allocation range.
pub fn output_bytes(atoms: usize) -> Result<u64> {
    linear_bytes(atoms, 32)
}

fn correction_bytes(atoms: usize) -> Result<u64> {
    // Radii, correction and corrected-charge construction, beside raw charges.
    linear_bytes(atoms, 32)
}

fn linear_bytes(atoms: usize, stride: u64) -> Result<u64> {
    u64::try_from(atoms)
        .ok()
        .and_then(|n| n.checked_mul(stride))
        .and_then(|n| n.checked_add(4096))
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(overflow)
}

/// Complete simultaneous native preparation, execution, correction and output.
/// Inputs remain caller-funded. Quotes use actual embedded atomic bases and
/// fixed grid controls; moving coordinates with the same valid layout do not
/// change the allowance. Only [`output_bytes`] remains charged after return.
///
/// # Errors
/// Propagates native input, grid, preparation-memory and cancellation refusals,
/// and checked-size overflow. No SCF or grid evaluation is performed.
pub fn workspace_bytes(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    grid: GridSettings,
    with_cm5: bool,
) -> Result<u64> {
    let native = super::native_workspace_bytes(ctx, mol, basis, grid)?;
    let correction = if with_cm5 {
        correction_bytes(mol.len())?
    } else {
        0
    };
    native
        .checked_add(correction)
        .and_then(|n| n.checked_add(output_bytes(mol.len()).ok()?))
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(overflow)
}

/// Fully admitted native Hirshfeld charges and optional unchanged CM5 correction.
///
/// Uses the existing neutral fractional-occupation references, quadrature and
/// reduction order, not Hirshfeld-I. No normalization or additional molecular
/// SCF is introduced. Output and temporary owners are siblings so returning a
/// charge vector cannot retain the entire grid/provider workspace.
///
/// # Errors
/// Propagates native validation/convergence/arithmetic errors, CM5 table
/// refusals, memory exhaustion and cancellation, including stage-exit callbacks.
pub fn charges(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    grid: GridSettings,
    with_cm5: bool,
) -> Result<Owned> {
    ctx.check_cancelled()?;
    let memory = ctx.reserve_memory(output_bytes(mol.len())?)?;
    let correction = with_cm5
        .then(|| ctx.reserve_memory(correction_bytes(mol.len())?))
        .transpose()?;
    let value = {
        let _stage = ctx.stage("hirshfeld-owned");
        ctx.check_cancelled()?;
        let mut value = super::charges_native(ctx, mol, basis, density, grid)?;
        if with_cm5 {
            let _stage = ctx.stage("cm5-correction");
            ctx.check_cancelled()?;
            let corrected = qemicore_props::cm5::cm5(mol, &value.charges)?;
            if corrected.len() != mol.len() || corrected.iter().any(|v| !v.is_finite()) {
                return Err(QError::Numeric {
                    operation: "native CM5 correction".into(),
                    message: "nonfinite or malformed corrected charges".into(),
                });
            }
            value.cm5 = Some(corrected);
        }
        value
    };
    ctx.check_cancelled()?;
    drop(correction);
    Ok(Owned { value, memory })
}

fn overflow() -> QError {
    QError::Numeric {
        operation: "hirshfeld.owned".into(),
        message: "neutral-stockholder storage size overflow".into(),
    }
}

#[cfg(test)]
mod tests;
