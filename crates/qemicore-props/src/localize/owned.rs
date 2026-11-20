//! Funded native localization without changing Jacobi arithmetic or orbital order.
use super::{BasisSet, Ctx, Localized, Matrix, Molecule, QError, Result, Scheme};
use qemicore_ints::MdEngine;

/// Complete native output with independently retained parent funding.
#[derive(Debug)]
pub struct Owned {
    value: Localized,
    _memory: Ctx,
}

impl Owned {
    /// Borrow coefficients and descriptors while their funding remains live.
    pub fn value(&self) -> &Localized {
        &self.value
    }

    /// Explicitly transfer subsequent storage responsibility to the caller.
    pub fn into_value(self) -> Localized {
        self.value
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "props.localize.owned".into(),
        message: message.into(),
    }
}

/// Existing conservative retained-localization algebra allowance.
///
/// Prices both live atom-block collections, moment matrices, projection and
/// transpose scratch, orbitals, vector headers and native/wire descriptors.
/// Uses the function count as a conservative occupied-count bound. Integral
/// kernel scratch and output retained after the call are additional.
/// # Errors
/// Refuses zero dimensions, checked overflow and non-addressable storage.
pub fn algebra_bytes(functions: usize, atoms: usize) -> Result<u64> {
    if functions == 0 || atoms == 0 {
        return Err(invalid("nonzero basis and atom counts required"));
    }
    let n = u64::try_from(functions).map_err(|_| invalid("workspace overflow"))?;
    let a = u64::try_from(atoms).map_err(|_| invalid("workspace overflow"))?;
    n.checked_mul(n)
        .and_then(|n2| a.checked_mul(2)?.checked_add(40)?.checked_mul(n2))
        .and_then(|v| v.checked_add(a.checked_mul(n)?.checked_mul(2)?))
        .and_then(|v| v.checked_add(a.checked_add(n)?.checked_mul(32)?))
        .and_then(|v| v.checked_mul(8))
        .and_then(|v| v.checked_add(1 << 20))
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("workspace overflow"))
}

/// Coefficients, centroids, spreads and nested populations, with capacity slack.
/// # Errors
/// Refuses empty/invalid dimensions and checked output-size overflow.
pub fn output_bytes(functions: usize, occupied: usize, atoms: usize) -> Result<u64> {
    if occupied == 0 || occupied > functions || atoms == 0 {
        return Err(invalid(
            "expected 1..=functions occupied columns and nonzero atoms",
        ));
    }
    let n = u64::try_from(functions).map_err(|_| invalid("output overflow"))?;
    let a = u64::try_from(atoms).map_err(|_| invalid("output overflow"))?;
    let o = u64::try_from(occupied).map_err(|_| invalid("output overflow"))?;
    n.checked_add(a)
        .and_then(|v| v.checked_mul(16))
        .and_then(|v| v.checked_add(128))
        .and_then(|v| v.checked_mul(o))
        .and_then(|v| v.checked_add(4096))
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("output overflow"))
}

/// Complete temporary native algebra and one sequential integral-kernel peak.
///
/// Borrowed caller inputs and independently retained output are additional.
/// Covers native Cartesian/pure Gaussian shells through l=6, not other engines
/// or process RSS. No wavefunction normalization or chemical validity is implied.
/// # Errors
/// Refuses malformed geometry/basis/atom owners, overflow and cancellation.
pub fn workspace_bytes(ctx: &Ctx, mol: &Molecule, basis: &BasisSet) -> Result<u64> {
    let view = crate::moment_validation::basis(ctx, mol, basis)?;
    if view.shells().iter().any(|s| s.atom >= mol.len()) {
        return Err(invalid("Gaussian shell atom owner is outside the molecule"));
    }
    algebra_bytes(view.dimension(), mol.len())?
        .checked_add(MdEngine::moment_workspace_bytes(ctx, basis)?)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("native workspace overflow"))
}

/// Localize the supplied occupied frame using the existing native producer.
///
/// Temporary algebra/integral work releases on return; only the independently
/// funded complete output remains. This is not a new localization definition or
/// a global-optimum certificate. The legacy generic-engine API remains separate.
/// # Errors
/// Propagates input/scientific errors, memory exhaustion and cancellation,
/// including final owner-stage exit. Refuses nonfinite inputs or outputs.
pub fn localize(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    coefficients: &Matrix<f64>,
    occupied: usize,
    scheme: Scheme,
) -> Result<Owned> {
    let workspace = workspace_bytes(ctx, mol, basis)?;
    let n = basis.n_functions();
    let output = output_bytes(n, occupied, mol.len())?;
    if coefficients.rows() != n || occupied > coefficients.cols() || !coefficients.all_finite() {
        return Err(invalid(
            "finite occupied coefficient matrix must match the basis",
        ));
    }
    ctx.memory().check(
        workspace
            .checked_add(output)
            .ok_or_else(|| invalid("peak overflow"))?,
    )?;
    let memory = ctx.reserve_memory(output)?;
    let value = {
        let work = ctx.reserve_memory(workspace)?;
        let stage = work.stage("properties/localization-owned");
        stage.check_cancelled()?;
        let value = super::localize(
            stage.ctx(),
            &MdEngine,
            mol,
            basis,
            coefficients,
            occupied,
            scheme,
        )?;
        finite(&value)?;
        drop(stage);
        ctx.check_cancelled()?;
        value
    };
    Ok(Owned {
        value,
        _memory: memory,
    })
}

fn finite(value: &Localized) -> Result<()> {
    if value.coefficients.all_finite()
        && value
            .centroids
            .iter()
            .flatten()
            .chain(&value.spreads)
            .chain(value.populations.iter().flatten())
            .all(|v| v.is_finite())
        && value.functional_before.is_finite()
        && value.functional_after.is_finite()
    {
        Ok(())
    } else {
        Err(QError::Numeric {
            operation: "props.localize.owned".into(),
            message: "nonfinite localized coefficients or descriptors".into(),
        })
    }
}

#[cfg(test)]
mod tests;
