//! Nuclear derivative of the native scalar picture-changed dipole expectation.
use crate::Dipole;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::relativistic::x2c::{MolecularHamiltonian, response};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, dual::Dual, workspace::Reservation};

/// Native complete-operator/density product rule, not a field-energy response.
pub const CONVENTION: &str = "sf-x2c-rkb-dipole-nuclear-response/1";
/// One MiB dual density, nine MiB retained molecular response and position work.
/// This also dominates the 42 MiB molecular response preparation peak.
pub const WORKSPACE_BYTES: u64 = (10 << 20) + response::POSITION_DIRECTION_BYTES;
/// Relative metric electron-count and charge-conserving tangent check.
pub const ELECTRON_TOLERANCE: f64 = 1e-7;

/// Inline expectation/tangent evidence; caller density relaxation is not inferred.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Response {
    /// Electric dipole about the physical nuclear-charge centre, e Bohr.
    pub dipole: Dipole,
    /// Electric dipole about fixed coordinate zero, e Bohr.
    pub fixed_origin_au: [f64; 3],
    /// Derivative at fixed coordinate zero per nuclear displacement, e.
    pub fixed_origin_derivative: [f64; 3],
    /// Derivative following the physical charge centre, e.
    pub moving_origin_derivative: [f64; 3],
    /// Physical nuclear-charge-centre tangent, dimensionless.
    pub origin_derivative: [f64; 3],
    /// Actual Tr(PS), never normalized to the declared electron count.
    pub electron_count: f64,
    /// Actual Tr(P'S + PS'), never projected to zero.
    pub electron_count_derivative: f64,
    /// Raw differentiated lifted-metric defect, not a dipole-error bound.
    pub metric_residual: f64,
}

/// Compose both component-lift/moment derivatives with a supplied AO tangent.
///
/// Uses native molecular response and the full scalar RKB position product
/// rule. Point/Gaussian nuclei and fixed contractions/radii are preserved.
/// Both input matrices must describe the same atom-attached two-component AO
/// basis. Actual count and count tangent must satisfy [`ELECTRON_TOLERANCE`]
/// times max(1,N), with tangent scaled by max(1,max|direction|). The returned
/// fixed-origin reconstruction retains residual count/tangent, not rounded Q.
/// No SCF, displaced evaluation or external engine is used; the caller must
/// establish relaxation/root provenance. This is not an IR intensity, a
/// field-energy derivative, electronic stability or physical-error certificate.
///
/// # Errors
/// Refuses mismatched/nonfinite/asymmetric matrices, malformed seeds, incorrect
/// metric count/tangent, unmatched molecular Hamiltonian, native domain/numeric
/// failures, insufficient combined memory or cancellation without partial output.
pub fn evaluate(
    ctx: &Ctx,
    mol: &Molecule,
    h: &MolecularHamiltonian<'_>,
    density: &Matrix<f64>,
    tangent: &Matrix<f64>,
    direction: &[[f64; 3]],
) -> Result<Response> {
    ctx.check_cancelled()?;
    let n = h.overlap.rows();
    for p in [density, tangent] {
        if p.rows() != n
            || p.cols() != n
            || !p.all_finite()
            || !p.is_symmetric(1e-12 * p.max_abs().max(1.))
        {
            return Err(invalid(
                "requires matching finite symmetric density and tangent",
            ));
        }
    }
    if direction.len() != mol.len() || direction.iter().flatten().any(|x| !x.is_finite()) {
        return Err(invalid("requires one finite Cartesian seed per atom"));
    }
    let work = ctx
        .child("x2c-dipole-response")
        .reserve_memory(WORKSPACE_BYTES)?;
    let result = {
        let _stage = work.stage("evaluate");
        calculate(&work, mol, h, density, tangent, direction)?
    };
    work.check_cancelled()?;
    Ok(result)
}

fn calculate(
    ctx: &Ctx,
    mol: &Molecule,
    h: &MolecularHamiltonian<'_>,
    density: &Matrix<f64>,
    tangent: &Matrix<f64>,
    direction: &[[f64; 3]],
) -> Result<Response> {
    let _memory = Reservation::new(ctx, 1 << 20)?;
    let mut p = Matrix::zeros(density.rows(), density.cols());
    for i in 0..density.rows() {
        for j in 0..density.cols() {
            p.set(
                i,
                j,
                Dual {
                    value: density.get(i, j),
                    derivative: tangent.get(i, j),
                },
            );
        }
    }
    let origin = origin(mol, direction)?;
    let reference = response::Molecular::new(ctx, mol, h)?;
    let operators = reference.position(ctx, direction, origin)?;
    let count = crate::expectation::density_matrix(ctx, &p, &operators.overlap)?;
    let expected = f64::from(mol.n_electrons()?);
    let scale = direction
        .iter()
        .flatten()
        .map(|x| x.abs())
        .fold(1., f64::max);
    if !count.value.is_finite()
        || !count.derivative.is_finite()
        || (count.value - expected).abs() > ELECTRON_TOLERANCE * expected.max(1.)
        || count.derivative.abs() / scale > ELECTRON_TOLERANCE * expected.max(1.)
    {
        return Err(invalid(
            "metric electron count or charge-conserving tangent disagrees",
        ));
    }
    let mut moving = [Dual::constant(0.); 3];
    let mut nuclear_charge = 0.;
    for (a, seed) in mol.atoms.iter().zip(direction) {
        let z = f64::from(a.z);
        nuclear_charge += z;
        let r = [a.position.x, a.position.y, a.position.z];
        for k in 0..3 {
            moving[k] += Dual::constant(z)
                * (Dual {
                    value: r[k],
                    derivative: seed[k],
                } - origin[k]);
        }
    }
    for (moment, operator) in moving.iter_mut().zip(&operators.position) {
        *moment -= crate::expectation::density_matrix(ctx, &p, operator)?;
    }
    let charge = Dual::constant(nuclear_charge) - count;
    let fixed: [Dual; 3] = std::array::from_fn(|k| moving[k] + charge * origin[k]);
    if moving
        .iter()
        .chain(&fixed)
        .any(|x| !x.value.is_finite() || !x.derivative.is_finite())
    {
        return Err(invalid("nonfinite dipole value or tangent"));
    }
    Ok(Response {
        dipole: Dipole {
            au: moving.map(|x| x.value),
            origin: origin.map(|x| x.value),
        },
        fixed_origin_au: fixed.map(|x| x.value),
        fixed_origin_derivative: fixed.map(|x| x.derivative),
        moving_origin_derivative: moving.map(|x| x.derivative),
        origin_derivative: origin.map(|x| x.derivative),
        electron_count: count.value,
        electron_count_derivative: count.derivative,
        metric_residual: operators.metric_residual,
    })
}

fn origin(mol: &Molecule, direction: &[[f64; 3]]) -> Result<[Dual; 3]> {
    let value = super::charge_centre(mol)?;
    let mut derivative = [0.; 3];
    let mut charge = 0.;
    for (a, seed) in mol.atoms.iter().zip(direction) {
        let z = f64::from(a.z);
        charge += z;
        for k in 0..3 {
            derivative[k] += z * seed[k];
        }
    }
    Ok(std::array::from_fn(|k| Dual {
        value: value[k],
        derivative: derivative[k] / charge,
    }))
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "x2c.dipole-response".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
