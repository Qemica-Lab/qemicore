//! Frozen-core effective-ion dipole response; no electronic solver or fallback.
use super::{ELECTRON_TOLERANCE, PairedBasis};
use crate::Dipole;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::autodiff::{self, moments};
use qemicore_mol::Point;
use qemicore_tensor::{dense::Matrix, dual::Dual, workspace::Reservation};

const DENSITY_BYTES: u64 = 1 << 20;
/// Complete dual-density plus sequential moment-output/kernel admission.
pub const WORKSPACE_BYTES: u64 = DENSITY_BYTES + moments::OUTPUT_BYTES + moments::WORKSPACE_BYTES;
/// Versioned effective-ion product rule with actual metric-count diagnostics.
pub const CONVENTION: &str = "paired-ecp-frozen-spherical-core-dipole-response/1";

/// Inline result; input density provenance and electronic relaxation are not inferred.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Response {
    /// Dipole about the physical nuclear-charge centre, in e Bohr.
    pub dipole: Dipole,
    /// Dipole about fixed coordinate zero, in e Bohr.
    pub fixed_origin_au: [f64; 3],
    /// Fixed-origin nuclear directional derivative, in e.
    pub fixed_origin_derivative: [f64; 3],
    /// Derivative following the physical nuclear-charge centre, in e.
    pub moving_origin_derivative: [f64; 3],
    /// Physical nuclear-charge-centre tangent, dimensionless.
    pub origin_derivative: [f64; 3],
    /// Actual Tr(PS), never normalized to the declared occupation.
    pub electron_count: f64,
    /// Actual Tr(P'S + PS'), checked against zero, never projected out.
    pub electron_count_derivative: f64,
}

/// Validate the native s/p/d, at-most-32-AO derivative domain and quote its peak.
/// Caller-owned paired data and input densities are excluded; output is inline.
/// # Errors
/// Propagates native domain, molecular validation and cancellation errors.
pub fn workspace_bytes(ctx: &Ctx, pair: &PairedBasis) -> Result<u64> {
    ctx.check_cancelled()?;
    pair.molecule().validate()?;
    autodiff::validate(pair.molecule(), pair.basis())?;
    Ok(WORKSPACE_BYTES)
}

/// Contract `mu' = sum (Z-core) R' - Tr(P' r + P r')` with native dual moments.
///
/// Seeds and both densities must refer to this immutable pair's moving AO basis.
/// Physical Z defines the moving origin; effective Z-core defines ionic moments.
/// The actual metric count must match valence occupation within
/// [`super::ELECTRON_TOLERANCE`] times max(1,N). Its tangent must be zero within
/// the same tolerance times max(1,max|direction|). Neither density is repaired.
/// Moving-origin moments are assembled directly; fixed-origin reconstruction
/// retains the actual residual count and its tangent, not a rounded integer Q.
///
/// No SCF, core polarization/reconstruction, effective-operator correction,
/// relaxation certificate, IR intensity or physical-accuracy bound is supplied.
/// # Errors
/// Refuses malformed/nonfinite/asymmetric densities or seeds, wrong metric
/// count/tangent, native derivative-domain failures, nonfinite arithmetic,
/// insufficient complete admission and cancellation, without partial output.
pub fn evaluate(
    ctx: &Ctx,
    pair: &PairedBasis,
    density: &Matrix<f64>,
    density_derivative: &Matrix<f64>,
    direction: &[[f64; 3]],
) -> Result<Response> {
    let bytes = workspace_bytes(ctx, pair)?;
    let n = pair.basis().n_functions();
    for p in [density, density_derivative] {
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
    if direction.len() != pair.molecule().len()
        || direction.iter().flatten().any(|x| !x.is_finite())
    {
        return Err(invalid("requires one finite Cartesian direction per atom"));
    }
    let work = ctx.child("ecp-dipole-response").reserve_memory(bytes)?;
    let value = {
        let _stage = work.stage("evaluate");
        work.check_cancelled()?;
        calculate(&work, pair, density, density_derivative, direction)?
    };
    work.check_cancelled()?;
    Ok(value)
}

fn calculate(
    ctx: &Ctx,
    pair: &PairedBasis,
    density: &Matrix<f64>,
    tangent: &Matrix<f64>,
    direction: &[[f64; 3]],
) -> Result<Response> {
    let _memory = Reservation::new(ctx, DENSITY_BYTES)?;
    let n = density.rows();
    let mut p = Matrix::<Dual>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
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
    let origin = origin(pair, direction)?;
    let contract = |powers, stage| -> Result<Dual> {
        let value = {
            let _stage = ctx.stage(stage);
            ctx.check_cancelled()?;
            let moment = moments::assemble(
                ctx,
                pair.molecule(),
                pair.basis(),
                powers,
                Point::bohr(origin[0].value, origin[1].value, origin[2].value),
                direction,
                origin.map(|v| v.derivative),
            )?;
            crate::expectation::density_matrix(ctx, &p, moment.matrix())?
        };
        ctx.check_cancelled()?;
        if !value.value.is_finite() || !value.derivative.is_finite() {
            return Err(invalid("nonfinite moment contraction"));
        }
        Ok(value)
    };
    let count = contract([0; 3], "overlap")?;
    let expected = (pair.occupation().alpha + pair.occupation().beta) as f64;
    let scale = direction
        .iter()
        .flatten()
        .map(|x| x.abs())
        .fold(1., f64::max);
    if (count.value - expected).abs() > ELECTRON_TOLERANCE * expected.max(1.)
        || count.derivative.abs() / scale > ELECTRON_TOLERANCE * expected.max(1.)
    {
        return Err(invalid(
            "metric valence count or charge-conserving tangent disagrees",
        ));
    }
    let mut moving = [Dual::constant(0.); 3];
    let mut ion_charge = 0.;
    for ((atom, potential), seed) in pair
        .molecule()
        .atoms
        .iter()
        .zip(pair.potentials())
        .zip(direction)
    {
        let z = f64::from(potential.local().effective_charge());
        ion_charge += z;
        let r = [atom.position.x, atom.position.y, atom.position.z];
        for k in 0..3 {
            moving[k] += Dual::constant(z)
                * (Dual {
                    value: r[k],
                    derivative: seed[k],
                } - origin[k]);
        }
    }
    for (k, stage) in ["dipole-x", "dipole-y", "dipole-z"].into_iter().enumerate() {
        let mut powers = [0; 3];
        powers[k] = 1;
        moving[k] -= contract(powers, stage)?;
    }
    let charge = Dual::constant(ion_charge) - count;
    let fixed = std::array::from_fn(|k| moving[k] + charge * origin[k]);
    finish(origin, moving, fixed, count)
}

fn origin(pair: &PairedBasis, direction: &[[f64; 3]]) -> Result<[Dual; 3]> {
    let value = crate::x2c::charge_centre(pair.molecule())?;
    let mut derivative = [0.; 3];
    let mut charge = 0.;
    for (atom, seed) in pair.molecule().atoms.iter().zip(direction) {
        let z = f64::from(atom.z);
        charge += z;
        for k in 0..3 {
            derivative[k] += z * seed[k];
        }
    }
    let origin = std::array::from_fn(|k| Dual {
        value: value[k],
        derivative: derivative[k] / charge,
    });
    if origin.iter().any(|v| !v.derivative.is_finite()) {
        return Err(invalid("nonfinite physical-origin tangent"));
    }
    Ok(origin)
}

fn finish(origin: [Dual; 3], moving: [Dual; 3], fixed: [Dual; 3], count: Dual) -> Result<Response> {
    if moving
        .iter()
        .chain(&fixed)
        .any(|v| !v.value.is_finite() || !v.derivative.is_finite())
    {
        return Err(invalid("nonfinite dipole value or tangent"));
    }
    Ok(Response {
        dipole: Dipole {
            au: moving.map(|v| v.value),
            origin: origin.map(|v| v.value),
        },
        fixed_origin_au: fixed.map(|v| v.value),
        fixed_origin_derivative: fixed.map(|v| v.derivative),
        moving_origin_derivative: moving.map(|v| v.derivative),
        origin_derivative: origin.map(|v| v.derivative),
        electron_count: count.value,
        electron_count_derivative: count.derivative,
    })
}
fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "props.ecp.directional".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
