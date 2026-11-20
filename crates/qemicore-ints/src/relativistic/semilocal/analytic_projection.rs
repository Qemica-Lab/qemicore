//! Contracted AO projections for the explicit analytic-angular ECP driver.
use super::{
    PreparedShell,
    analytic_angular::{Moments, ProjectionMoments, projection_moments},
};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{basis::SampleScalar, dual::Real, reduce::sum_real};

/// AO-major rows of the same nine harmonics as `angular_grid`.
/// Only the first shell.size() rows are occupied. Offset is ECP minus AO centre,
/// in Bohr; radius is in Bohr. The caller owns/prices prepared-shell storage.
/// This fixed-stack contraction applies no radial measure or ECP coefficient.
pub(super) fn project<R: Real + SampleScalar>(
    ctx: &Ctx,
    shell: &PreparedShell<'_>,
    radius: f64,
    offset: [R; 3],
) -> Result<[[R; 9]; 6]> {
    ctx.check_cancelled()?;
    if shell.shell.l > 2
        || shell.shell.exponents.is_empty()
        || shell.shell.exponents.len() > 12
        || shell.shell.exponents.len() != shell.shell.coefficients.len()
        || shell.shell.coefficients.iter().any(|c| !c.is_finite())
        || shell.components.is_empty()
        || shell.components.len() > 6
        || shell
            .components
            .iter()
            .any(|(p, n)| !n.is_finite() || p.iter().any(|p| !(0..=2).contains(p)))
        || shell.transform.len() != shell.components.len() * shell.shell.size()
        || shell.transform.iter().any(|x| !x.is_finite())
    {
        return Err(QError::InvalidInput {
            field: "ecp.angular_projection".into(),
            message: "require a finite prepared s/p/d shell with 1..=12 matching primitives".into(),
        });
    }
    let mut cartesian = [[R::ZERO; 9]; 6];
    for (&alpha, &weight) in shell.shell.exponents.iter().zip(&shell.shell.coefficients) {
        ctx.check_cancelled()?;
        let moments = projection_moments(ctx, alpha, radius, offset)?;
        accumulate(&mut cartesian, shell, &moments, weight, radius)?;
    }
    let mut result = [[R::ZERO; 9]; 6];
    for (row, values) in result.iter_mut().enumerate().take(shell.shell.size()) {
        for (m, value) in values.iter_mut().enumerate() {
            let mut products = [R::ZERO; 6];
            for (cart, product) in products.iter_mut().enumerate().take(shell.components.len()) {
                *product = cartesian[cart][m]
                    * R::from_f64(shell.transform[cart * shell.shell.size() + row]);
            }
            *value = sum_real(&products[..shell.components.len()]);
            if !value.is_finite() {
                return Err(QError::Numeric {
                    operation: "analytic ECP angular projection".into(),
                    message: "nonfinite contracted value or derivative".into(),
                });
            }
        }
    }
    ctx.check_cancelled()?;
    Ok(result)
}

fn polynomial<R: Real>(power: i32, offset: R, radius: R) -> [R; 3] {
    match power {
        0 => [R::ONE, R::ZERO, R::ZERO],
        1 => [offset, radius, R::ZERO],
        2 => [
            offset * offset,
            R::from_f64(2.) * offset * radius,
            radius * radius,
        ],
        _ => unreachable!("validated s/p/d component"),
    }
}

fn accumulate<R: Real>(
    cartesian: &mut [[R; 9]; 6],
    shell: &PreparedShell<'_>,
    projection: &ProjectionMoments<R>,
    weight: f64,
    radius: f64,
) -> Result<()> {
    // The nine harmonics depend on the sub-powers alone, and the components of
    // one shell repeat them; each triple is expanded where it is first needed.
    let mut expanded: [Option<[R; 9]>; 27] = [None; 27];
    for (values, &(powers, norm)) in cartesian.iter_mut().zip(&shell.components) {
        let factors: [[R; 3]; 3] = std::array::from_fn(|i| {
            polynomial(powers[i], projection.ao_offset[i], R::from_f64(radius))
        });
        let powers = powers.map(|p| usize::try_from(p).expect("nonnegative component"));
        for x in 0..=powers[0] {
            for y in 0..=powers[1] {
                for z in 0..=powers[2] {
                    let coefficient = R::from_f64(weight)
                        * R::from_f64(norm)
                        * factors[0][x]
                        * factors[1][y]
                        * factors[2][z];
                    let slot = &mut expanded[(x * 3 + y) * 3 + z];
                    let row = if let Some(row) = *slot {
                        row
                    } else {
                        let row = harmonics(&projection.moments, [x, y, z], projection.origin)?;
                        *slot = Some(row);
                        row
                    };
                    for (value, harmonic) in values.iter_mut().zip(row) {
                        *value += coefficient * harmonic;
                    }
                }
            }
        }
    }
    Ok(())
}

fn harmonics<R: Real>(moments: &Moments<R>, powers: [usize; 3], origin: [R; 3]) -> Result<[R; 9]> {
    let get = |shift: [usize; 3]| -> Result<R> {
        let factors: [[R; 3]; 3] = std::array::from_fn(|i| {
            polynomial(
                i32::try_from(shift[i]).expect("harmonic degree at most two"),
                origin[i],
                R::ONE,
            )
        });
        let mut value = R::ZERO;
        for x in 0..=shift[0] {
            for y in 0..=shift[1] {
                for z in 0..=shift[2] {
                    value += factors[0][x]
                        * factors[1][y]
                        * factors[2][z]
                        * moments.moment([powers[0] + x, powers[1] + y, powers[2] + z])?;
                }
            }
        }
        Ok(value)
    };
    let s = R::from_f64((1. / (4. * std::f64::consts::PI)).sqrt());
    let p = R::from_f64((3. / (4. * std::f64::consts::PI)).sqrt());
    let d = R::from_f64((15. / (4. * std::f64::consts::PI)).sqrt());
    Ok([
        s * get([0, 0, 0])?,
        p * get([1, 0, 0])?,
        p * get([0, 1, 0])?,
        p * get([0, 0, 1])?,
        d * get([1, 1, 0])?,
        d * get([0, 1, 1])?,
        d / R::from_f64(2. * 3_f64.sqrt()) * (R::from_f64(3.) * get([0, 0, 2])? - get([0, 0, 0])?),
        d * get([1, 0, 1])?,
        d / R::from_f64(2.) * (get([2, 0, 0])? - get([0, 2, 0])?),
    ])
}

#[cfg(test)]
#[path = "analytic_projection/tests.rs"]
mod tests;
