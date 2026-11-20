//! Solvent-accessible surface areas of a union of spheres, atom by atom.
//!
//! # What is computed
//!
//! For each sphere `k` of radius `a_k`, the area of its surface that lies
//! outside every other sphere: the per-atom solvent-accessible surface area
//! when the radii are van der Waals radii plus a solvent radius. This is the
//! hard-edged geometric area — a point is exposed or it is not — which is what
//! a surface tension multiplies in [`crate::smd`]. It is a different object
//! from the smooth, switched cavity of [`crate::cavity`], whose areas are
//! blurred over one surface element by design.
//!
//! # How
//!
//! Slice sphere `k` perpendicular to the laboratory `z` axis. By Archimedes'
//! hat-box theorem the area element of a sphere is `a dz dφ`, so
//!
//! ```text
//! A_k = a_k ∫_{−a_k}^{a_k} L(z) dz
//! ```
//!
//! where `L(z)` is the exposed angle on the circle of latitude at height `z`.
//! On that circle the part buried by another sphere `j` is one arc, found in
//! closed form: with the circle's radius `ρ = √(a² − z²)`, the in-plane
//! offset `D` and azimuth `φ_0` of `j`'s centre and its height offset `h`, a
//! point at azimuth `φ` is inside `j` when
//!
//! ```text
//! cos(φ − φ_0) > (ρ² + D² + (z − h)² − b_j²) / (2ρD)
//! ```
//!
//! The arcs of all neighbours are merged exactly, so `L(z)` carries no
//! angular discretisation at all. In `z`, every neighbour buries a spherical
//! cap of sphere `k`, and the two heights where that cap begins and ends are
//! where its arc appears, vanishes or swallows the whole circle — the only
//! places `L` has a jump or a square-root edge. The `z` range is split there,
//! and each piece is integrated by the midpoint rule after a cosine
//! substitution that absorbs a square-root edge at either end, with weights
//! normalised so that a constant is integrated exactly. What remains is the
//! kink where two neighbours' arcs begin to overlap, which the rule passes at
//! second order. An isolated sphere, and a sphere cut only by neighbours on
//! the slicing axis, are exact; the general error is measured in the tests
//! against the two-sphere closed form.
//!
//! # Invariance
//!
//! Translation moves every slice rigidly and changes nothing but rounding.
//! Rotation moves the slicing axis relative to the molecule, so areas are
//! rotation-invariant only to the quadrature error, which the tests bound.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use std::f64::consts::PI;

use crate::cavity::Sphere;

/// Default number of slices per sphere.
pub const DEFAULT_SLICES: usize = 2000;

/// The most slices per sphere accepted: the work is linear in it, and beyond
/// this the quadrature error is below the rounding of a sum of this length.
pub const MAX_SLICES: usize = 1_000_000;

/// The most spheres accepted. The neighbour search is a dense pair loop,
/// `O(N²)` once, and each sphere's slices visit its overlapping neighbours.
pub const MAX_SPHERES: usize = 10_000;

/// How finely the `z` integral is resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Settings {
    /// Quadrature points in `z` per sphere, shared among its pieces, at least
    /// 1 (each piece receives at least eight).
    pub slices: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            slices: DEFAULT_SLICES,
        }
    }
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "sasa".into(),
        message,
    }
}

/// The exposed angle, in radians, of the circle of latitude at height `z`
/// (relative to the sphere's centre) of a sphere of radius `radius`, given
/// its neighbours as `(offset of centre, radius)`.
fn exposed_angle(
    radius: f64,
    z: f64,
    neighbours: &[([f64; 3], f64)],
    arcs: &mut Vec<[f64; 2]>,
) -> f64 {
    let ring = (radius * radius - z * z).max(0.0).sqrt();
    arcs.clear();
    for (offset, other) in neighbours {
        let planar = offset[0].hypot(offset[1]);
        let height = z - offset[2];
        let base = ring * ring + planar * planar + height * height - other * other;
        if planar <= 1e-14 * radius || ring == 0.0 {
            // On the axis (or at a pole) the whole circle is at one distance
            // from the neighbour's centre: all buried or none.
            if base < 0.0 {
                return 0.0;
            }
            continue;
        }
        let threshold = base / (2.0 * ring * planar);
        if threshold >= 1.0 {
            continue;
        }
        if threshold <= -1.0 {
            return 0.0;
        }
        let half = threshold.acos();
        let centre = offset[1].atan2(offset[0]);
        let (mut start, mut end) = (centre - half, centre + half);
        // Bring the arc into [0, 2π), splitting it if it wraps.
        if start < 0.0 {
            start += 2.0 * PI;
            end += 2.0 * PI;
        }
        if end > 2.0 * PI {
            arcs.push([start, 2.0 * PI]);
            arcs.push([0.0, end - 2.0 * PI]);
        } else {
            arcs.push([start, end]);
        }
    }
    if arcs.is_empty() {
        return 2.0 * PI;
    }
    arcs.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    let mut buried = 0.0;
    let mut current = arcs[0];
    for arc in &arcs[1..] {
        if arc[0] <= current[1] {
            current[1] = current[1].max(arc[1]);
        } else {
            buried += current[1] - current[0];
            current = *arc;
        }
    }
    buried += current[1] - current[0];
    (2.0 * PI - buried).max(0.0)
}

/// The heights, relative to the sphere's centre, at which neighbour
/// `(offset, other)` starts or stops cutting the circles of latitude of a
/// sphere of radius `radius`: the extremes in `z` of the spherical cap it
/// buries, `a cos(θ_u ± θ_c)`, with `θ_u` the polar angle of the neighbour's
/// direction and `θ_c` the cap's angular radius. Between consecutive heights
/// the buried arc of this neighbour varies smoothly.
fn breakpoints(radius: f64, offset: [f64; 3], other: f64, out: &mut Vec<f64>) {
    let distance = (offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2]).sqrt();
    let plane = (distance * distance + radius * radius - other * other) / (2.0 * distance);
    let cap = (plane / radius).clamp(-1.0, 1.0).acos();
    let polar = (offset[2] / distance).clamp(-1.0, 1.0).acos();
    for angle in [polar + cap, polar - cap] {
        let z = radius * angle.cos();
        if z > -radius && z < radius {
            out.push(z);
        }
    }
}

/// `∫ L(z) dz` over `[−a, a]`, split at every neighbour's breakpoints.
///
/// On each piece `[z_0, z_1]` the substitution `z = z_0 + (z_1 − z_0)(1 −
/// cos t)/2` absorbs the square-root edge of an arc appearing or vanishing at
/// either end, and the midpoint rule in `t` follows; its weights
/// `∝ sin t` are normalised to sum to the piece's length, so a piece on which
/// `L` is constant — every piece, for a neighbour on the slicing axis — is
/// integrated exactly. The pieces share the `slices` points in proportion to
/// their lengths, at least eight each.
fn integrate_slices(
    radius: f64,
    neighbours: &[([f64; 3], f64)],
    slices: usize,
    arcs: &mut Vec<[f64; 2]>,
) -> f64 {
    let mut cuts = vec![-radius, radius];
    for (offset, other) in neighbours {
        breakpoints(radius, *offset, *other, &mut cuts);
    }
    cuts.sort_by(f64::total_cmp);
    cuts.dedup_by(|a, b| (*a - *b).abs() <= 1e-14 * radius);
    let mut total = 0.0;
    let mut weights = Vec::new();
    for piece in cuts.windows(2) {
        let (start, end) = (piece[0], piece[1]);
        let length = end - start;
        if length <= 0.0 {
            continue;
        }
        // At most `slices` points (bounded by MAX_SLICES), so the count fits.
        let share = (slices as f64 * length / (2.0 * radius)).ceil();
        // `share` is a non-negative whole number no larger than `slices`.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let count = (share as usize).max(8);
        let step = PI / count as f64;
        weights.clear();
        weights.extend((0..count).map(|i| ((i as f64 + 0.5) * step).sin()));
        let norm: f64 = weights.iter().sum();
        let mut sum = 0.0;
        for (i, weight) in weights.iter().enumerate() {
            let t = (i as f64 + 0.5) * step;
            let z = start + 0.5 * length * (1.0 - t.cos());
            sum += weight * exposed_angle(radius, z, neighbours, arcs);
        }
        total += length * sum / norm;
    }
    total
}

/// The exposed area of every sphere, in the square of the unit the spheres
/// are given in, in sphere order.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for an empty list, a non-finite centre, a
/// non-positive or non-finite radius, or a slice count outside
/// `1..=`[`MAX_SLICES`]; [`QError::Unsupported`] above [`MAX_SPHERES`]
/// spheres; [`QError::Cancelled`] on cancellation.
pub fn exposed_areas(ctx: &Ctx, spheres: &[Sphere], settings: Settings) -> Result<Vec<f64>> {
    ctx.check_cancelled()?;
    if spheres.is_empty() {
        return Err(invalid("a surface area needs at least one sphere".into()));
    }
    if spheres.len() > MAX_SPHERES {
        return Err(QError::Unsupported {
            what: format!(
                "a solvent-accessible surface of {} spheres (at most {MAX_SPHERES})",
                spheres.len()
            ),
            hint: Some("the neighbour search is a dense pair loop".into()),
        });
    }
    if !(1..=MAX_SLICES).contains(&settings.slices) {
        return Err(invalid(format!(
            "the slice count must be between 1 and {MAX_SLICES}, got {}",
            settings.slices
        )));
    }
    for (index, sphere) in spheres.iter().enumerate() {
        if !sphere.centre.iter().all(|c| c.is_finite()) {
            return Err(invalid(format!("sphere {index} has a non-finite centre")));
        }
        if !(sphere.radius.is_finite() && sphere.radius > 0.0) {
            return Err(invalid(format!(
                "sphere {index} has radius {}; a radius must be positive and finite",
                sphere.radius
            )));
        }
    }
    let slices = settings.slices;
    let mut areas = Vec::with_capacity(spheres.len());
    let mut arcs = Vec::new();
    for (k, sphere) in spheres.iter().enumerate() {
        ctx.check_cancelled()?;
        let radius = sphere.radius;
        let mut neighbours = Vec::new();
        let mut swallowed = false;
        for (j, other) in spheres.iter().enumerate() {
            if j == k {
                continue;
            }
            let offset = [
                other.centre[0] - sphere.centre[0],
                other.centre[1] - sphere.centre[1],
                other.centre[2] - sphere.centre[2],
            ];
            let distance =
                (offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2]).sqrt();
            if distance >= radius + other.radius {
                continue;
            }
            if distance + radius <= other.radius {
                // Sphere k lies wholly inside j. Identical spheres would each
                // swallow the other; the earlier one keeps its surface.
                let identical = distance == 0.0 && radius.to_bits() == other.radius.to_bits();
                if !identical || j < k {
                    swallowed = true;
                    break;
                }
                continue;
            }
            neighbours.push((offset, other.radius));
        }
        if swallowed {
            areas.push(0.0);
            continue;
        }
        if neighbours.is_empty() {
            areas.push(4.0 * PI * radius * radius);
            continue;
        }
        areas.push(radius * integrate_slices(radius, &neighbours, slices, &mut arcs));
    }
    Ok(areas)
}

/// The buried arcs, merged and in `[0, 2π)`, of the circle `centre + ρ(cos φ
/// e₁ + sin φ e₂)` inside any of `others` (centre, radius); `None` if the
/// whole circle is buried.
fn buried_arcs(
    centre: [f64; 3],
    ring: f64,
    frame: [[f64; 3]; 2],
    others: &[([f64; 3], f64)],
) -> Option<Vec<[f64; 2]>> {
    let mut arcs: Vec<[f64; 2]> = Vec::new();
    for (other, radius) in others {
        let w = [
            other[0] - centre[0],
            other[1] - centre[1],
            other[2] - centre[2],
        ];
        let along = [
            w[0] * frame[0][0] + w[1] * frame[0][1] + w[2] * frame[0][2],
            w[0] * frame[1][0] + w[1] * frame[1][1] + w[2] * frame[1][2],
        ];
        let planar = along[0].hypot(along[1]);
        let base = w[0] * w[0] + w[1] * w[1] + w[2] * w[2] + ring * ring - radius * radius;
        if planar <= 1e-14 * ring.max(*radius) {
            // Every point of the circle is at one distance from this centre.
            if base < 0.0 {
                return None;
            }
            continue;
        }
        let threshold = base / (2.0 * ring * planar);
        if threshold >= 1.0 {
            continue;
        }
        if threshold <= -1.0 {
            return None;
        }
        let half = threshold.acos();
        let middle = along[1].atan2(along[0]);
        let (mut start, mut end) = (middle - half, middle + half);
        if start < 0.0 {
            start += 2.0 * PI;
            end += 2.0 * PI;
        }
        if end > 2.0 * PI {
            arcs.push([start, 2.0 * PI]);
            arcs.push([0.0, end - 2.0 * PI]);
        } else {
            arcs.push([start, end]);
        }
    }
    arcs.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    let mut merged: Vec<[f64; 2]> = Vec::with_capacity(arcs.len());
    for arc in arcs {
        match merged.last_mut() {
            Some(last) if arc[0] <= last[1] => last[1] = last[1].max(arc[1]),
            _ => merged.push(arc),
        }
    }
    Some(merged)
}

/// `Σ_k w_k ∂A_k/∂c_m` for every sphere `m`: the gradient, with respect to
/// the sphere centres, of a weighted sum of the exposed areas
/// [`exposed_areas`] computes, in area units per length unit.
///
/// # The derivative
///
/// Moving neighbour `j` of sphere `k` moves only the circle on which `j`
/// cuts `k`, and the exposed area changes by the sweep of the *exposed*
/// arcs of that circle. With `p(φ)` the circle, `d = |c_j − c_k|` and `a`
/// the radius of `k`, a point of `k`'s surface is inside `j` where
/// `|p − c_j|² < b²`; displacing `c_j` by `δ` moves that boundary along the
/// surface by `(p − c_j)·δ / (d sin θ)`, normal to the circle, and the
/// circle's length element is `a sin θ dφ`. So
///
/// ```text
/// ∂A_k/∂c_j = −(a/d) ∫_exposed (p(φ) − c_j) dφ,    ∂A_k/∂c_k = −Σ_j ∂A_k/∂c_j
/// ```
///
/// the integral taken in closed form over the arcs of the circle that no
/// third sphere buries (found as [`exposed_areas`] finds its arcs). For a
/// single neighbour it is the derivative of the closed-form cap area,
/// `πa(d² − a² + b²)/d²` along the line of centres.
///
/// This is the derivative of the exact area. [`exposed_areas`] evaluates
/// that area by a quadrature in slices whose error, and so the derivative of
/// its error, falls with [`Settings::slices`]; the two agree to that error,
/// which the tests measure.
///
/// # Errors
/// As [`exposed_areas`], and [`QError::InvalidInput`] if `weights` does not
/// have one finite entry per sphere.
#[allow(
    clippy::too_many_lines,
    reason = "the neighbour classification must mirror exposed_areas line for line"
)]
pub fn exposed_area_gradient(
    ctx: &Ctx,
    spheres: &[Sphere],
    weights: &[f64],
) -> Result<Vec<[f64; 3]>> {
    ctx.check_cancelled()?;
    if spheres.is_empty() {
        return Err(invalid("a surface area needs at least one sphere".into()));
    }
    if spheres.len() > MAX_SPHERES {
        return Err(QError::Unsupported {
            what: format!(
                "a solvent-accessible surface of {} spheres (at most {MAX_SPHERES})",
                spheres.len()
            ),
            hint: Some("the neighbour search is a dense pair loop".into()),
        });
    }
    for (index, sphere) in spheres.iter().enumerate() {
        if !(sphere.centre.iter().all(|c| c.is_finite())
            && sphere.radius.is_finite()
            && sphere.radius > 0.0)
        {
            return Err(invalid(format!(
                "sphere {index} has a non-finite centre or a radius that is not positive"
            )));
        }
    }
    if weights.len() != spheres.len() || weights.iter().any(|w| !w.is_finite()) {
        return Err(invalid(format!(
            "{} weights for {} spheres; one finite weight per sphere is needed",
            weights.len(),
            spheres.len()
        )));
    }
    let mut out = vec![[0.0; 3]; spheres.len()];
    for (k, sphere) in spheres.iter().enumerate() {
        ctx.check_cancelled()?;
        if weights[k] == 0.0 {
            continue;
        }
        let radius = sphere.radius;
        // Neighbours whose sphere meets this one's surface, as the areas
        // classify them; a swallowed sphere has no area and no derivative.
        let mut cutting: Vec<usize> = Vec::new();
        let mut swallowed = false;
        for (j, other) in spheres.iter().enumerate() {
            if j == k {
                continue;
            }
            let offset = [
                other.centre[0] - sphere.centre[0],
                other.centre[1] - sphere.centre[1],
                other.centre[2] - sphere.centre[2],
            ];
            let distance =
                (offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2]).sqrt();
            if distance >= radius + other.radius {
                continue;
            }
            if distance + radius <= other.radius {
                let identical = distance == 0.0 && radius.to_bits() == other.radius.to_bits();
                if !identical || j < k {
                    swallowed = true;
                    break;
                }
                continue;
            }
            if distance + other.radius <= radius {
                // Wholly inside this sphere: it cuts no surface.
                continue;
            }
            cutting.push(j);
        }
        if swallowed {
            continue;
        }
        for &j in &cutting {
            let other = &spheres[j];
            let offset = [
                other.centre[0] - sphere.centre[0],
                other.centre[1] - sphere.centre[1],
                other.centre[2] - sphere.centre[2],
            ];
            let distance =
                (offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2]).sqrt();
            let axis = [
                offset[0] / distance,
                offset[1] / distance,
                offset[2] / distance,
            ];
            let cosine = (distance * distance + radius * radius - other.radius * other.radius)
                / (2.0 * radius * distance);
            let sine = (1.0 - cosine * cosine).max(0.0).sqrt();
            let ring = radius * sine;
            let centre = [
                sphere.centre[0] + radius * cosine * axis[0],
                sphere.centre[1] + radius * cosine * axis[1],
                sphere.centre[2] + radius * cosine * axis[2],
            ];
            // An orthonormal frame of the circle's plane.
            let helper = if axis[0].abs() < 0.9 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            let along = helper[0] * axis[0] + helper[1] * axis[1] + helper[2] * axis[2];
            let mut first = [
                helper[0] - along * axis[0],
                helper[1] - along * axis[1],
                helper[2] - along * axis[2],
            ];
            let length = (first[0] * first[0] + first[1] * first[1] + first[2] * first[2]).sqrt();
            for value in &mut first {
                *value /= length;
            }
            let second = [
                axis[1] * first[2] - axis[2] * first[1],
                axis[2] * first[0] - axis[0] * first[2],
                axis[0] * first[1] - axis[1] * first[0],
            ];
            let others: Vec<([f64; 3], f64)> = cutting
                .iter()
                .filter(|&&m| m != j)
                .map(|&m| (spheres[m].centre, spheres[m].radius))
                .collect();
            let Some(buried) = buried_arcs(centre, ring, [first, second], &others) else {
                continue;
            };
            // The exposed arcs: the complement of the buried ones.
            let mut exposed: Vec<[f64; 2]> = Vec::with_capacity(buried.len() + 1);
            let mut cursor = 0.0;
            for arc in &buried {
                if arc[0] > cursor {
                    exposed.push([cursor, arc[0]]);
                }
                cursor = cursor.max(arc[1]);
            }
            if cursor < 2.0 * PI {
                exposed.push([cursor, 2.0 * PI]);
            }
            // ∫ (p − c_j) dφ = Δφ (centre − c_j) + ρ [e₁ (sin φ₂ − sin φ₁) − e₂ (cos φ₂ − cos φ₁)].
            let mut integral = [0.0; 3];
            for arc in &exposed {
                let span = arc[1] - arc[0];
                let (s, c) = (arc[1].sin() - arc[0].sin(), arc[1].cos() - arc[0].cos());
                for axis_index in 0..3 {
                    integral[axis_index] += span * (centre[axis_index] - other.centre[axis_index])
                        + ring * (first[axis_index] * s - second[axis_index] * c);
                }
            }
            let scale = -weights[k] * radius / distance;
            for axis_index in 0..3 {
                out[j][axis_index] += scale * integral[axis_index];
                out[k][axis_index] -= scale * integral[axis_index];
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sphere(centre: [f64; 3], radius: f64) -> Sphere {
        Sphere { centre, radius }
    }

    #[test]
    fn an_isolated_sphere_and_a_buried_one_have_their_closed_forms() {
        let ctx = Ctx::new();
        let areas =
            exposed_areas(&ctx, &[sphere([0.3, 0.0, -1.0], 1.7)], Settings::default()).unwrap();
        assert!((areas[0] - 4.0 * PI * 1.7 * 1.7).abs() < 1e-12);
        let areas = exposed_areas(
            &ctx,
            &[sphere([0.0; 3], 3.0), sphere([0.5, 0.2, 0.0], 1.0)],
            Settings::default(),
        )
        .unwrap();
        assert!((areas[0] - 4.0 * PI * 9.0).abs() < 1e-9 * areas[0]);
        assert_eq!(areas[1].to_bits(), 0.0_f64.to_bits());
        // Two identical, coincident spheres: one surface, counted once.
        let twins = exposed_areas(
            &ctx,
            &[sphere([1.0; 3], 2.0), sphere([1.0; 3], 2.0)],
            Settings::default(),
        )
        .unwrap();
        assert!((twins[0] - 16.0 * PI).abs() < 1e-12 && twins[1] == 0.0);
    }

    /// The two-sphere closed form `πa(d² − a² + b²)/d²` along the line of
    /// centres, and a three-sphere case against central differences of the
    /// sliced areas at a fine resolution.
    #[test]
    fn the_area_gradient_has_its_closed_form_and_matches_differences() {
        let ctx = Ctx::new();
        let (a, b, d) = (2.0, 1.5, 2.6);
        let pair = [sphere([0.0; 3], a), sphere([0.0, 0.0, d], b)];
        let g = exposed_area_gradient(&ctx, &pair, &[1.0, 0.0]).unwrap();
        let closed = PI * a * (d * d - a * a + b * b) / (d * d);
        assert!((g[1][2] - closed).abs() < 1e-12, "{} vs {closed}", g[1][2]);
        assert!((g[0][2] + closed).abs() < 1e-12);
        assert!(g[1][0].abs() < 1e-12 && g[1][1].abs() < 1e-12);

        let centres = [
            [0.0, 0.0, 0.0],
            [0.3, 0.9, 2.2],
            [-1.6, 0.4, -0.9],
            [0.2, -1.9, 0.8],
        ];
        let radii = [2.0, 1.6, 1.7, 1.5];
        let weights = [1.0, -0.4, 0.7, 0.3];
        let build = |centres: &[[f64; 3]; 4]| -> Vec<Sphere> {
            centres
                .iter()
                .zip(radii)
                .map(|(c, r)| sphere(*c, r))
                .collect()
        };
        let analytic = exposed_area_gradient(&ctx, &build(&centres), &weights).unwrap();
        let fine = Settings { slices: 200_000 };
        let h = 1e-4;
        for atom in 0..4 {
            for axis in 0..3 {
                let value = |sign: f64| {
                    let mut moved = centres;
                    moved[atom][axis] += sign * h;
                    let areas = exposed_areas(&ctx, &build(&moved), fine).unwrap();
                    areas.iter().zip(&weights).map(|(a, w)| a * w).sum::<f64>()
                };
                let numerical = (value(1.0) - value(-1.0)) / (2.0 * h);
                assert!(
                    (numerical - analytic[atom][axis]).abs() < 1e-6,
                    "{atom} {axis}: {} vs {numerical}",
                    analytic[atom][axis]
                );
            }
        }
        // Translation: the gradient sums to zero.
        for axis in 0..3 {
            let total: f64 = analytic.iter().map(|g| g[axis]).sum();
            assert!(total.abs() < 1e-11, "{total:e}");
        }
    }

    #[test]
    fn malformed_inputs_are_refused() {
        let ctx = Ctx::new();
        let good = sphere([0.0; 3], 1.0);
        assert_eq!(
            exposed_areas(&ctx, &[], Settings::default())
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        for bad in [
            sphere([f64::NAN, 0.0, 0.0], 1.0),
            sphere([0.0; 3], 0.0),
            sphere([0.0; 3], f64::INFINITY),
        ] {
            assert_eq!(
                exposed_areas(&ctx, &[good, bad], Settings::default())
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        for slices in [0, MAX_SLICES + 1] {
            assert_eq!(
                exposed_areas(&ctx, &[good], Settings { slices })
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        let many = vec![good; MAX_SPHERES + 1];
        assert_eq!(
            exposed_areas(&ctx, &many, Settings::default())
                .unwrap_err()
                .code(),
            "UNSUPPORTED"
        );
        let cancelled = Ctx::new();
        cancelled.cancel_token().cancel();
        assert_eq!(
            exposed_areas(&cancelled, &[good], Settings::default())
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
    }
}
