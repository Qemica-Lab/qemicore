use super::{BASIS_TOLERANCE, Ctx, Molecule, NormalMode, Result, dot, geometry, invalid};
use crate::project::RigidModes;
use qemicore_common::units::ELECTRON_MASSES_PER_U;

pub(super) fn build(
    ctx: &Ctx,
    molecule: &Molecule,
    masses: &[f64],
    modes: &[NormalMode],
) -> Result<Vec<Vec<f64>>> {
    let origin = molecule.atoms[0].position;
    let (normalized, _) = geometry::normalize(molecule, [origin.x, origin.y, origin.z])?;
    let largest = masses.iter().copied().fold(0., f64::max);
    let weights: Vec<_> = masses.iter().map(|m| m / largest).collect();
    if weights.contains(&0.) {
        return Err(invalid("mass ratios are unrepresentable"));
    }
    let rigid = RigidModes::mass_weighted(&normalized, &weights);
    if rigid.count() != 6 {
        return Err(invalid("six external modes must be resolved"));
    }
    let mut vectors: Vec<Vec<f64>> = Vec::with_capacity(modes.len());
    for mode in modes {
        ctx.check_cancelled()?;
        validate_mode(mode, masses)?;
        let q = weighted_unit(&mode.displacements, masses)?;
        if rigid.rigid_fraction(&q) > BASIS_TOLERANCE.powi(2)
            || vectors
                .iter()
                .any(|old| dot(old, &q).abs() > BASIS_TOLERANCE)
        {
            return Err(invalid(
                "mode basis is not orthonormal and non-rigid in the supplied mass metric",
            ));
        }
        vectors.push(q);
    }
    Ok(vectors)
}

fn validate_mode(mode: &NormalMode, masses: &[f64]) -> Result<()> {
    let mut norm = 0.;
    let mut mass_u = 0.;
    for (d, m) in mode.displacements.iter().zip(masses) {
        for &v in d {
            if !v.is_finite() {
                return Err(invalid("nonfinite mode displacement"));
            }
            norm += v * v;
            mass_u += m * (v * v);
        }
    }
    let expected = mass_u * ELECTRON_MASSES_PER_U;
    if !norm.is_finite()
        || (norm - 1.).abs() > BASIS_TOLERANCE
        || !expected.is_finite()
        || expected <= 0.
        || !mode.reduced_mass.is_finite()
        || mode.reduced_mass <= 0.
        || (mode.reduced_mass / expected - 1.).abs() > BASIS_TOLERANCE
    {
        return Err(invalid(
            "expected Cartesian-unit modes with matching electron-mass effective masses",
        ));
    }
    Ok(())
}

pub(super) fn weighted_unit(vectors: &[[f64; 3]], masses: &[f64]) -> Result<Vec<f64>> {
    let mut q: Vec<_> = vectors
        .iter()
        .zip(masses)
        .flat_map(|(v, m)| v.map(|x| x * m.sqrt()))
        .collect();
    let scale = q.iter().map(|v| v.abs()).fold(0., f64::max);
    if !scale.is_finite() || scale <= 0. || q.iter().any(|v| !v.is_finite()) {
        return Err(invalid("unrepresentable mass-weighted direction"));
    }
    for v in &mut q {
        *v /= scale;
    }
    let norm = dot(&q, &q).sqrt();
    for v in &mut q {
        *v /= norm;
    }
    Ok(q)
}
