//! Nuclear dipole response from a supplied spin-summed density and its tangent.
//! No SCF dependency: obtaining a relaxed, charge-conserving density is the
//! caller's responsibility. Native position tangents include basis-center motion.

use super::Dipole;
use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::autodiff::position;
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, dual::Dual, workspace::Reservation};

/// Scratch for the supplied dual density in the at-most-32-AO proof domain.
pub const WORKSPACE_BYTES: u64 = 1 << 20;

/// Dipole and its derivative, retaining both fixed- and moving-origin meanings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Response {
    /// Dipole about the center of nuclear charge, in e*Bohr.
    pub dipole: Dipole,
    /// Dipole about fixed coordinate zero, in e*Bohr.
    pub fixed_origin_au: [f64; 3],
    /// Derivative about fixed zero, in e. Suitable for a fixed-origin IR consumer.
    pub fixed_origin_derivative: [f64; 3],
    /// Derivative following the center of nuclear charge, in e.
    pub moving_origin_derivative: [f64; 3],
    /// Derivative of the center of nuclear charge, dimensionless.
    pub origin_derivative: [f64; 3],
}

/// Contract `mu' = sum Z R' - Tr(P' r) - Tr(P r')` in fixed order.
///
/// `density_derivative` must be in the same moving AO basis and nuclear
/// direction as `density`; neither stationarity nor electron conservation is
/// established here. For a physical density at fixed molecular charge Q, the
/// moving-center derivative is `mu' - Q O'`. No inverse metric is inserted.
/// All-electron, fixed electron count only; ECP/model charges are not inferred.
///
/// # Errors
/// Refuses malformed/nonfinite/nonsymmetric densities and invalid molecules,
/// inherits native position assembly's bounded AD domain and seed validation,
/// and propagates cancellation, memory and nonfinite arithmetic failures.
pub fn evaluate(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    density_derivative: &Matrix<f64>,
    direction: &[[f64; 3]],
) -> Result<Response> {
    ctx.check_cancelled()?;
    mol.validate()?;
    qemicore_ints::autodiff::validate(mol, basis)?;
    let n = basis.n_functions();
    for matrix in [density, density_derivative] {
        if matrix.rows() != n || matrix.cols() != n || !matrix.all_finite() {
            return Err(invalid("densities must be finite nbf by nbf matrices"));
        }
        for i in 0..n {
            for j in 0..i {
                if (matrix.get(i, j) - matrix.get(j, i)).abs() > 1e-10 {
                    return Err(invalid("densities must be symmetric"));
                }
            }
        }
    }
    let position = position::assemble(ctx, mol, basis, direction)?;
    let _scratch = Reservation::new(ctx, WORKSPACE_BYTES)?;
    let mut p = Matrix::<Dual>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            p.set(
                i,
                j,
                Dual {
                    value: density.get(i, j),
                    derivative: density_derivative.get(i, j),
                },
            );
        }
    }
    let mut nuclear = [Dual::constant(0.); 3];
    let mut nuclear_charge = 0.;
    for (atom, seed) in mol.atoms.iter().zip(direction) {
        let z = f64::from(atom.z);
        let r = [atom.position.x, atom.position.y, atom.position.z];
        nuclear_charge += z;
        for k in 0..3 {
            nuclear[k] += Dual {
                value: z * r[k],
                derivative: z * seed[k],
            };
        }
    }
    let origin = nuclear.map(|v| v / Dual::constant(nuclear_charge));
    let mut fixed = nuclear;
    for (component, axis) in fixed.iter_mut().zip(&position.axes) {
        *component -= crate::expectation::density_matrix(ctx, &p, axis)?;
    }
    let moving = [0, 1, 2].map(|k| fixed[k] - Dual::constant(f64::from(mol.charge)) * origin[k]);
    if fixed
        .iter()
        .chain(&moving)
        .chain(&origin)
        .any(|v| !v.value.is_finite() || !v.derivative.is_finite())
    {
        return Err(QError::Numeric {
            operation: "dipole directional response".into(),
            message: "nonfinite dipole or origin response".into(),
        });
    }
    ctx.check_cancelled()?;
    Ok(Response {
        dipole: Dipole {
            au: moving.map(|v| v.value),
            origin: origin.map(|v| v.value),
        },
        fixed_origin_au: fixed.map(|v| v.value),
        fixed_origin_derivative: fixed.map(|v| v.derivative),
        moving_origin_derivative: moving.map(|v| v.derivative),
        origin_derivative: origin.map(|v| v.derivative),
    })
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "props.dipole.directional".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
