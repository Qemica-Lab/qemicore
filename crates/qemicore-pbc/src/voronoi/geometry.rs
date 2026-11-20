//! Half-space clipping in a face's oriented plane, normalized to radius one.
use super::{Result, error};
use qemicore_common::ctx::Ctx;

#[derive(Clone, Copy)]
pub(super) struct Plane {
    pub offset: [i64; 3],
    pub normal: [f64; 3],
    pub distance: f64,
}

pub(super) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}
pub(super) fn norm(a: [f64; 3]) -> f64 {
    a[0].hypot(a[1]).hypot(a[2])
}
pub(super) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(super) fn face(ctx: &Ctx, index: usize, planes: &[Plane]) -> Result<f64> {
    let face = planes[index];
    let axis = (0..3)
        .min_by(|&i, &j| face.normal[i].abs().total_cmp(&face.normal[j].abs()))
        .unwrap();
    let mut seed = [0.; 3];
    seed[axis] = 1.;
    let tangent = cross(face.normal, seed);
    let u = tangent.map(|x| x / norm(tangent));
    let v = cross(face.normal, u);
    let centre = face.normal.map(|x| x * face.distance / 2.);
    // Every Voronoi vertex is within unit radius. A square of half-width two
    // strictly contains its projection onto this face plane.
    let mut polygon = vec![[-2., -2.], [2., -2.], [2., 2.], [-2., 2.]];
    let mut next = Vec::with_capacity(super::MAX_PLANES + 4);
    for (j, plane) in planes.iter().enumerate() {
        ctx.check_cancelled()?;
        if j == index {
            continue;
        }
        let normal = [dot(plane.normal, u), dot(plane.normal, v)];
        let rhs = plane.distance / 2. - dot(plane.normal, centre);
        clip(&polygon, &mut next, normal, rhs)?;
        std::mem::swap(&mut polygon, &mut next);
        if polygon.len() < 3 {
            return Ok(0.);
        }
    }
    let mut area = 0.;
    // Fan cross-products subtract the first vertex, avoiding area cancellation
    // for small off-centre polygons in the normalized face coordinates.
    for pair in polygon[1..].windows(2) {
        let a = [pair[0][0] - polygon[0][0], pair[0][1] - polygon[0][1]];
        let b = [pair[1][0] - polygon[0][0], pair[1][1] - polygon[0][1]];
        area += a[0] * b[1] - a[1] * b[0];
    }
    if !area.is_finite() || area < -super::AREA_RESOLUTION {
        return Err(error("invalid oriented face polygon"));
    }
    Ok(area.abs() / 2.)
}

fn clip(
    polygon: &[[f64; 2]],
    output: &mut Vec<[f64; 2]>,
    normal: [f64; 2],
    rhs: f64,
) -> Result<()> {
    output.clear();
    if polygon.is_empty() {
        return Ok(());
    }
    let value = |p: [f64; 2]| normal[0] * p[0] + normal[1] * p[1] - rhs;
    let mut previous = polygon[polygon.len() - 1];
    let mut before = value(previous);
    for &point in polygon {
        let after = value(point);
        if (before > 0.) != (after > 0.) {
            let t = before / (before - after);
            let crossing = std::array::from_fn(|a| previous[a] + t * (point[a] - previous[a]));
            if !t.is_finite() || !(0. ..=1.).contains(&t) || crossing.iter().any(|x| !x.is_finite())
            {
                return Err(error("face intersection is not representable"));
            }
            output.push(crossing);
        }
        if after <= 0. {
            output.push(point);
        }
        if output.len() > super::MAX_PLANES + 4 {
            return Err(error("face polygon work limit exceeded"));
        }
        previous = point;
        before = after;
    }
    Ok(())
}
