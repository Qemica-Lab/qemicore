//! Projection in a validated periodic-image branch and final wrap-gauge checks.
use super::{Entry, action};
use crate::{Crystal, Lattice, Site, lattice::invalid};
use qemicore_common::{Result, ctx::Ctx, units::Length};
use qemicore_tensor::reduce;

pub(super) fn project(
    ctx: &Ctx,
    crystal: &Crystal,
    reference: &Entry<'_>,
    lattice: Lattice,
    initial: &action::Action<'_>,
    max_displacement: Length,
) -> Result<(Crystal, Vec<[f64; 3]>, f64)> {
    let n = crystal.sites().len();
    let wrapped: Vec<_> = crystal
        .sites()
        .iter()
        .map(|s| {
            ctx.check_cancelled()?;
            Lattice::wrap(s.fractional, [true; 3])
        })
        .collect::<Result<_>>()?;
    let mut corrections = vec![[0.; 3]; n];
    for (g, op) in reference.operations().iter().enumerate() {
        for (i, source) in wrapped.iter().enumerate() {
            ctx.check_cancelled()?;
            let image = initial.images[g * n + i];
            for axis in 0..3 {
                let transformed = reduce::dot(&op.rotation[axis].map(f64::from), source)
                    + f64::from(op.translation_twelfths[axis]) / 12.;
                let residual =
                    (transformed - f64::from(image.shift[axis])) - wrapped[image.target][axis];
                // Each operation contributes once per target, in fixed reference
                // order. Shared reduction preserves the serial scatter policy.
                corrections[image.target][axis] =
                    reduce::sum(&[corrections[image.target][axis], residual]);
            }
        }
    }
    let order = f64::from(
        u32::try_from(reference.operations().len())
            .map_err(|_| invalid("hall.fit", "reference order overflow"))?,
    );
    let mut sites = Vec::with_capacity(n);
    let mut displacement = 0.0_f64;
    for (site, correction) in crystal.sites().iter().zip(&mut corrections) {
        ctx.check_cancelled()?;
        let fractional = std::array::from_fn(|i| site.fractional[i] + correction[i] / order);
        *correction = std::array::from_fn(|i| fractional[i] - site.fractional[i]);
        let delta = lattice.cartesian(*correction)?;
        displacement = displacement.max(delta.x.hypot(delta.y).hypot(delta.z));
        sites.push(Site {
            z: site.z,
            fractional,
        });
    }
    if displacement > max_displacement.as_bohr() {
        return Err(invalid(
            "hall.fit",
            "internal site-displacement bound exceeded",
        ));
    }
    Ok((
        Crystal::new(ctx, lattice, [true; 3], sites)?,
        corrections,
        displacement,
    ))
}

pub(super) fn check_branch(
    ctx: &Ctx,
    original: &Crystal,
    fitted: &Crystal,
    corrections: &[[f64; 3]],
    reference: &Entry<'_>,
    initial: &action::Action<'_>,
    final_action: &action::Action<'_>,
) -> Result<()> {
    // Crossing a representative-cell face changes integer gauge, not the branch.
    let n = original.sites().len();
    let mut gauges = Vec::with_capacity(n);
    for (i, site) in fitted.sites().iter().enumerate() {
        ctx.check_cancelled()?;
        let wrapped = Lattice::wrap(original.sites()[i].fractional, [true; 3])?;
        let final_wrapped = Lattice::wrap(site.fractional, [true; 3])?;
        let mut gauge = [0; 3];
        for axis in 0..3 {
            gauge[axis] =
                action::image_shift(wrapped[axis] + corrections[i][axis] - final_wrapped[axis])?;
        }
        gauges.push(gauge);
    }
    for (g, op) in reference.operations().iter().enumerate() {
        for i in 0..n {
            ctx.check_cancelled()?;
            let before = initial.images[g * n + i];
            let after = final_action.images[g * n + i];
            let shift = std::array::from_fn(|axis| {
                before.shift[axis] + gauges[before.target][axis]
                    - (0..3)
                        .map(|j| op.rotation[axis][j] * gauges[i][j])
                        .sum::<i32>()
            });
            if after.target != before.target || after.shift != shift {
                return Err(invalid(
                    "hall.fit",
                    "fitting changed the periodic-image branch",
                ));
            }
        }
    }
    Ok(())
}
