//! Exact source-link and supplied action equations; no source f64 coordinates.
use super::super::{Form, math};
use qemicore_common::{Result, ctx::Ctx};

pub(super) fn emit(
    ctx: &Ctx,
    form: &Form<'_, '_>,
    columns: usize,
    mut accept: impl FnMut(&Ctx, Vec<i128>) -> Result<()>,
) -> Result<()> {
    let candidates = form.candidates();
    let coordinates = candidates.coordinate_transform().map(|r| r.map(i128::from));
    let images = candidates.primitive_images();
    let representatives = candidates.representatives();
    let child = ctx.child("rows");
    for (site, &mapped) in candidates.mapping().iter().enumerate() {
        let representative = representatives[mapped];
        for (axis, &coefficients) in coordinates.iter().enumerate() {
            child.check_cancelled()?;
            let mut row = vec![0; columns];
            site_coefficients(&mut row, site, coefficients, 1)?;
            site_coefficients(&mut row, representative, coefficients, -1)?;
            row[columns - 1] = math::sub(
                i128::from(images[representative][axis]),
                i128::from(images[site][axis]),
            )?;
            accept(&child, row)?;
        }
    }
    let denominator = i128::from(form.denominator());
    let members = candidates
        .groups()
        .group(form.group_index())
        .ok_or_else(|| super::failure("missing original group"))?;
    for (g, &member) in members.iter().enumerate() {
        let action = candidates
            .groups()
            .action(member)
            .ok_or_else(|| super::failure("missing original action"))?;
        let rotation = action.rotation.map(|r| r.map(i128::from));
        let transformed = math::product(rotation, coordinates)?;
        for (site, image) in action.images.iter().enumerate() {
            child.check_cancelled()?;
            let representative = representatives[site];
            let target = representatives[image.target];
            let shifted = math::vector(rotation, images[representative])?;
            for axis in 0..3 {
                let mut row = vec![0; columns];
                for (column, value) in row.iter_mut().take(3).enumerate() {
                    *value = math::mul(
                        denominator,
                        math::sub(coordinates[axis][column], transformed[axis][column])?,
                    )?;
                }
                site_coefficients(&mut row, representative, transformed[axis], denominator)?;
                site_coefficients(&mut row, target, coordinates[axis], -denominator)?;
                let offset = math::sub(
                    math::sub(i128::from(images[target][axis]), shifted[axis])?,
                    i128::from(image.shift[axis]),
                )?;
                row[columns - 1] = math::add(
                    i128::from(form.lifted_translation_numerators()[g][axis]),
                    math::mul(denominator, offset)?,
                )?;
                accept(&child, row)?;
            }
        }
    }
    Ok(())
}

fn site_coefficients(
    row: &mut [i128],
    site: usize,
    coefficients: [i128; 3],
    factor: i128,
) -> Result<()> {
    for (axis, coefficient) in coefficients.into_iter().enumerate() {
        let value = &mut row[3 + 3 * site + axis];
        *value = math::add(*value, math::mul(factor, coefficient)?)?;
    }
    Ok(())
}
