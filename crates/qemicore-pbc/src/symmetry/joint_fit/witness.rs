use super::{
    FRAME_RESIDUAL, Observation, Settings,
    math::{congruence, positive_power, product, spectrum, transpose, vector},
    projection::{Frame, Projected},
};
use crate::{
    Crystal, Lattice, Site,
    symmetry::lifted::{self, Resolution},
};
use qemicore_common::{Result, ctx::Ctx, units::Length};

pub(super) struct Witness {
    pub crystal: Crystal,
    pub translations: Vec<[f64; 3]>,
    pub corrections: Vec<[f64; 3]>,
    pub additional_corrections: Vec<[f64; 3]>,
    pub strain: f64,
    pub displacement: f64,
    pub site_residual: f64,
    pub product_residual: f64,
}

pub(super) fn check(
    ctx: &Ctx,
    source: &Crystal,
    frame: &Frame<'_>,
    resolution: &Resolution<'_>,
    projected: &Projected,
    settings: Settings,
) -> Result<Option<Witness>> {
    let Some((fitted_lattice, strain)) = realize_lattice(ctx, source, frame, projected, settings)?
    else {
        return Ok(None);
    };
    let sites: Vec<_> = source
        .sites()
        .iter()
        .zip(&projected.sites)
        .map(|(old, &site)| {
            ctx.check_cancelled()?;
            Ok(Site {
                z: old.z,
                fractional: vector(frame.inverse, site),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let mut corrections = Vec::with_capacity(sites.len());
    let mut displacement = 0_f64;
    for (old, new) in source.sites().iter().zip(&sites) {
        ctx.check_cancelled()?;
        let delta = std::array::from_fn(|a| new.fractional[a] - old.fractional[a]);
        let distance = norm(&fitted_lattice, delta)?;
        if distance > settings.max_site_displacement.as_bohr() {
            return Ok(None);
        }
        displacement = displacement.max(distance);
        corrections.push(delta);
    }
    let observations = frame.observations.as_ref().map_or(&[][..], |o| o.original);
    let Some((additional_corrections, additional_displacement)) = check_observations(
        ctx,
        &sites,
        &fitted_lattice,
        observations,
        settings.max_site_displacement.as_bohr(),
    )?
    else {
        return Ok(None);
    };
    displacement = displacement.max(additional_displacement);
    let crystal = Crystal::new(ctx, fitted_lattice, [true; 3], sites)?;
    let translations: Vec<_> = frame
        .rotations
        .iter()
        .zip(&frame.translations)
        .map(|(r, b)| {
            let transformed = vector(r.map(|row| row.map(f64::from)), projected.origin);
            std::array::from_fn(|a| b[a] + projected.origin[a] - transformed[a])
        })
        .collect();
    let Some(site_residual) = check_sites(ctx, &crystal, frame, &translations, settings)? else {
        return Ok(None);
    };
    let Some(product_residual) =
        check_products(ctx, &crystal, frame, resolution, &translations, settings)?
    else {
        return Ok(None);
    };
    Ok(Some(Witness {
        crystal,
        translations,
        corrections,
        additional_corrections,
        strain,
        displacement,
        site_residual,
        product_residual,
    }))
}

fn realize_lattice(
    ctx: &Ctx,
    source: &Crystal,
    frame: &Frame<'_>,
    projected: &Projected,
    settings: Settings,
) -> Result<Option<(Lattice, f64)>> {
    let h = congruence(frame.inverse, projected.metric_inverse);
    let (values, _) = spectrum(ctx, h)?;
    if values.iter().any(|v| !v.is_finite() || *v <= 0.) {
        return Ok(None);
    }
    let metric = positive_power(ctx, h, -1.)?;
    let dual = source
        .lattice()
        .reciprocal_vectors()
        .map(|r| r.map(|v| v / std::f64::consts::TAU));
    let stretch = positive_power(ctx, congruence(transpose(dual), metric), 0.5)?;
    let rows = product(source.lattice().vectors_bohr(), stretch);
    let fitted_lattice = Lattice::new(rows.map(|r| r.map(Length::bohr)))?;
    if fitted_lattice.is_right_handed() != source.lattice().is_right_handed() {
        return Ok(None);
    }
    // Recompute from the actual stored output, not the requested inverse metric.
    let actual = product(transpose(dual), fitted_lattice.vectors_bohr());
    if actual.iter().enumerate().any(|(i, r)| {
        r.iter()
            .enumerate()
            .any(|(j, v)| !v.is_finite() || (v - actual[j][i]).abs() > FRAME_RESIDUAL)
    }) {
        return Ok(None);
    }
    let (values, _) = spectrum(ctx, actual)?;
    if values.iter().any(|v| *v <= 0. || !v.is_finite()) {
        return Ok(None);
    }
    let strain = values.iter().fold(0_f64, |a, v| a.max((v - 1.).abs()));
    if strain > settings.max_principal_strain {
        return Ok(None);
    }
    Ok(Some((fitted_lattice, strain)))
}

type ObservationCorrections = (Vec<[f64; 3]>, f64);

fn check_observations(
    ctx: &Ctx,
    sites: &[Site],
    lattice: &Lattice,
    observations: &[Observation],
    bound: f64,
) -> Result<Option<ObservationCorrections>> {
    let mut corrections = Vec::with_capacity(observations.len());
    let mut maximum = 0_f64;
    for observation in observations {
        ctx.check_cancelled()?;
        let delta = std::array::from_fn(|a| {
            sites[observation.site].fractional[a] - observation.fractional[a]
        });
        let distance = norm(lattice, delta)?;
        if distance > bound {
            return Ok(None);
        }
        maximum = maximum.max(distance);
        corrections.push(delta);
    }
    Ok(Some((corrections, maximum)))
}

fn check_sites(
    ctx: &Ctx,
    crystal: &Crystal,
    frame: &Frame<'_>,
    translations: &[[f64; 3]],
    settings: Settings,
) -> Result<Option<f64>> {
    let rows = crystal.lattice().vectors_bohr();
    let metric = product(rows, transpose(rows));
    let n = crystal.sites().len();
    let mut residual = 0_f64;
    for (g, rotation) in frame.rotations.iter().enumerate() {
        ctx.check_cancelled()?;
        let r = rotation.map(|row| row.map(f64::from));
        let rotated = congruence(transpose(r), metric);
        for i in 0..3 {
            for j in 0..3 {
                let scale = metric[i][i].sqrt() * metric[j][j].sqrt();
                let delta = (rotated[i][j] - metric[i][j]).abs() / scale;
                if !delta.is_finite() || delta > FRAME_RESIDUAL {
                    return Ok(None);
                }
            }
        }
        for (i, site) in crystal.sites().iter().enumerate() {
            ctx.check_cancelled()?;
            let image = frame.images[g * n + i];
            let transformed = vector(r, site.fractional);
            let delta = std::array::from_fn(|a| {
                transformed[a] + translations[g][a]
                    - crystal.sites()[image.target].fractional[a]
                    - f64::from(image.shift[a])
            });
            let distance = norm(crystal.lattice(), delta)?;
            if distance > settings.validation_tolerance.as_bohr() {
                return Ok(None);
            }
            residual = residual.max(distance);
        }
    }
    Ok(Some(residual))
}

fn check_products(
    ctx: &Ctx,
    crystal: &Crystal,
    frame: &Frame<'_>,
    resolution: &Resolution<'_>,
    translations: &[[f64; 3]],
    settings: Settings,
) -> Result<Option<f64>> {
    let m = frame.rotations.len();
    let n = crystal.sites().len();
    let mut residual = 0_f64;
    for g in 0..m {
        for h in 0..m {
            ctx.check_cancelled()?;
            let gh = resolution.products()[g * m + h];
            let right = frame.images[h * n];
            let left = frame.images[g * n + right.target];
            let carry = lifted::carry(
                frame.rotations[g],
                left.shift.map(i64::from),
                right.shift.map(i64::from),
                frame.images[gh * n].shift.map(i64::from),
            )?;
            let transformed = vector(
                frame.rotations[g].map(|r| r.map(f64::from)),
                translations[h],
            );
            let delta = std::array::from_fn(|a| {
                translations[g][a] + transformed[a] - translations[gh][a] - carry[a] as f64
            });
            let distance = norm(crystal.lattice(), delta)?;
            if distance > settings.validation_tolerance.as_bohr() {
                return Ok(None);
            }
            residual = residual.max(distance);
        }
    }
    Ok(Some(residual))
}

fn norm(lattice: &Lattice, delta: [f64; 3]) -> Result<f64> {
    let p = lattice.cartesian(delta)?;
    Ok(p.x.hypot(p.y).hypot(p.z))
}
