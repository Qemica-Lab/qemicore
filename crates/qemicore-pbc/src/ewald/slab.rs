//! Two-dimensional (slab) Ewald sum for explicit point charges: periodic along
//! exactly two lattice vectors, vacuum on both sides along the plane normal.
//!
//! With alpha = 1/screening_length, in-plane cell area A, rho the in-plane and z
//! the signed normal separation of a pair, the energy is the real erfc sum over
//! in-plane images, minus the Gaussian self energy, plus
//!
//! ```text
//! E_h = pi/(2A) sum_ij q_i q_j sum_{h != 0} cos(h.rho_ij)/|h|
//!       [e^{hz} erfc(h/(2 alpha) + alpha z) + e^{-hz} erfc(h/(2 alpha) - alpha z)]
//! E_0 = -pi/A sum_ij q_i q_j [z erf(alpha z) + e^{-alpha^2 z^2}/(alpha sqrt(pi))]
//! ```
//!
//! with both sums over all ordered pairs including i = j. This is the Parry /
//! Heyes-Barber-Clarke form as written by Yeh and Berkowitz,
//! <https://doi.org/10.1063/1.479595>. The vectors h belong to the
//! two-dimensional reciprocal lattice of the two periodic vectors. E_0 is finite
//! only for a neutral cell, so no background convention exists here.
//!
//! The z dependence does not factor into one structure factor per h, so the
//! reciprocal part is an explicit pair-by-h sum.
use super::{
    Boundary, Calculation, ChargePolicy, Components, Settings, Work, bound, dot, norm,
    screened_radial, unsupported,
};
use crate::{Crystal, Lattice, crystal::admit, lattice::invalid};
use qemicore_common::{
    Result,
    ctx::Ctx,
    units::{Charge, Energy},
};
use qemicore_tensor::{
    dual::Real,
    reduce::{self, SlotAccumulator},
    special::erfc,
};
use std::f64::consts::{PI, TAU};

/// In-plane frame of the two periodic lattice vectors. `g` is the reciprocal
/// basis of that two-dimensional lattice: both vectors lie in the plane and
/// `a[i] . g[j] = 2 pi delta_ij`. The reciprocal vectors of the full 3D cell are
/// perpendicular to the open lattice vector instead, and are never used here.
struct Plane {
    periodic: [bool; 3],
    axes: [usize; 2],
    open: usize,
    a: [[f64; 3]; 2],
    g: [[f64; 3]; 2],
    normal: [f64; 3],
    area: f64,
    // Signed height of the open lattice vector along `normal`, and its in-plane
    // part in units of the periodic vectors. The open vector only locates sites.
    height: f64,
    tilt: [f64; 2],
}

fn plane(c: &Crystal) -> Result<Plane> {
    let periodic = c.periodic();
    let (axes, open) = match periodic {
        [true, true, false] => ([0, 1], 2),
        [true, false, true] => ([0, 2], 1),
        [false, true, true] => ([1, 2], 0),
        _ => return Err(unsupported("slab sums require exactly two periodic axes")),
    };
    let v = c.lattice().vectors_bohr();
    let a = [v[axes[0]], v[axes[1]]];
    let n = cross(a[0], a[1]);
    let area = norm(n);
    if !area.is_finite() || area <= 0.0 {
        return Err(invalid(
            "ewald.cell",
            "periodic lattice vectors do not span a resolved plane",
        ));
    }
    let normal = n.map(|x| x / area);
    let g = [cross(a[1], normal), cross(normal, a[0])].map(|w| w.map(|x| TAU * x / area));
    let height = dot(v[open], normal);
    let tilt = g.map(|w| dot(v[open], w) / TAU);
    if !g.iter().flatten().all(|x| x.is_finite())
        || !height.is_finite()
        || !tilt.iter().all(|x| x.is_finite())
    {
        return Err(invalid("ewald.cell", "unrepresentable in-plane frame"));
    }
    Ok(Plane {
        periodic,
        axes,
        open,
        a,
        g,
        normal,
        area,
        height,
        tilt,
    })
}

/// In-plane fractional coordinates wrapped into `[0, 1)` and the signed height
/// in Bohr. The open coordinate is never wrapped: two sites one open lattice
/// vector apart are distinct.
fn locate(plane: &Plane, fractional: [f64; 3]) -> Result<[f64; 3]> {
    let f = Lattice::wrap(fractional, plane.periodic)?;
    let lift = f[plane.open];
    let mut site = [0.0, 0.0, lift * plane.height];
    for (k, axis) in plane.axes.into_iter().enumerate() {
        let unwrapped = f[axis] + lift * plane.tilt[k];
        if !unwrapped.is_finite() || unwrapped.abs() >= 4_503_599_627_370_496.0 {
            return Err(invalid(
                "cell.fractional",
                "in-plane slab coordinate requires magnitude below 2^52",
            ));
        }
        let wrapped = unwrapped.rem_euclid(1.0);
        site[k] = if wrapped >= 1.0 || wrapped == 0.0 {
            0.0
        } else {
            wrapped
        };
    }
    if !site[2].is_finite() {
        return Err(invalid(
            "cell.fractional",
            "unrepresentable height above the periodic plane",
        ));
    }
    Ok(site)
}

/// Validate the slab-only conditions and bound candidate work, after the shared
/// input checks of the parent module.
pub(super) fn work_plan(ctx: &Ctx, c: &Crystal, charges: &[Charge], s: Settings) -> Result<Work> {
    // A net-charged sheet has a divergent energy per cell, and no compensating
    // background convention is implemented, so the policy itself is refused.
    if s.charge_policy != ChargePolicy::RequireNeutral {
        return Err(invalid(
            "ewald.charge_policy",
            "the 2d_vacuum boundary supports require_neutral only; no background convention exists for a slab",
        ));
    }
    let _memory = admit(ctx, charges.len(), 64)?;
    let plane = plane(c)?;
    let mut q = Vec::with_capacity(charges.len());
    for (site, charge) in c.sites().iter().zip(charges) {
        ctx.check_cancelled()?;
        locate(&plane, site.fractional)?;
        q.push(charge.as_elementary());
    }
    if reduce::sum(&q) != 0. {
        return Err(invalid(
            "ewald.charges",
            "net charge must be exactly zero for the 2d_vacuum boundary",
        ));
    }
    Ok(search(c, &plane, s)?.2)
}

fn search(c: &Crystal, plane: &Plane, s: Settings) -> Result<([i32; 2], [i32; 2], Work)> {
    let mut real = [0; 2];
    let mut reciprocal = [0; 2];
    for i in 0..2 {
        // Wrapped in-plane differences lie in (-1,1); the two-dimensional dual
        // basis bounds every image whose in-plane part passes the distance sphere.
        real[i] = bound(norm(plane.g[i]) / TAU * s.real_cutoff.as_bohr() + 1.0)?;
        reciprocal[i] =
            bound(norm(plane.a[i]) / TAU * (2.0 * s.reciprocal_cutoff.as_hartree()).sqrt())?;
    }
    let n = c.sites().len() as u64;
    let pairs = n
        .checked_add(1)
        .and_then(|p| p.checked_mul(n))
        .map(|p| p / 2)
        .ok_or_else(|| unsupported("site pair count overflow"))?;
    let real_trials = images(real)?
        .checked_mul(pairs)
        .ok_or_else(|| unsupported("real work overflow"))?;
    // Every reciprocal-box vector visits every unordered site pair, including self.
    let reciprocal_trials = images(reciprocal)?
        .checked_mul(pairs)
        .ok_or_else(|| unsupported("reciprocal work overflow"))?;
    if real_trials > s.max_real_trials || reciprocal_trials > s.max_reciprocal_trials {
        return Err(unsupported(
            "candidate work exceeds explicit real or reciprocal trial ceiling",
        ));
    }
    Ok((
        real,
        reciprocal,
        Work {
            real_trials,
            reciprocal_trials,
            real_terms: 0,
            reciprocal_vectors: 0,
        },
    ))
}

/// Finite slab sum. The caller has already run the parent `work_plan`, which
/// includes [`work_plan`] above.
pub(super) fn compute(
    ctx: &Ctx,
    crystal: &Crystal,
    charges: &[Charge],
    settings: Settings,
) -> Result<Calculation> {
    let plane = plane(crystal)?;
    let (real_bounds, reciprocal_bounds, mut work) = search(crystal, &plane, settings)?;
    let _memory = admit(ctx, charges.len(), 512)?;
    let crystal_hash = crystal.content_hash(ctx)?.to_string();
    let mut positions = Vec::with_capacity(charges.len());
    let mut q = Vec::with_capacity(charges.len());
    let mut q2 = Vec::with_capacity(charges.len());
    for (site, charge) in crystal.sites().iter().zip(charges) {
        ctx.check_cancelled()?;
        positions.push(locate(&plane, site.fractional)?);
        q.push(charge.as_elementary());
        q2.push(charge.as_elementary() * charge.as_elementary());
    }
    let squares = reduce::sum(&q2);
    let mut force = SlotAccumulator::new(3 * charges.len());
    let real = real_sum(
        ctx,
        &plane,
        &positions,
        &q,
        settings,
        real_bounds,
        &mut force,
        &mut work,
    )?;
    let modes = reciprocal_sum(
        ctx,
        &plane,
        &positions,
        &q,
        squares,
        settings,
        reciprocal_bounds,
        &mut force,
        &mut work,
    )?;
    let s = settings.screening_length.as_bohr();
    let planar = planar_sum(ctx, &plane, &positions, &q, squares, s, &mut force)?;
    // The reported reciprocal component is the whole Fourier part: nonzero
    // in-plane vectors plus the h = 0 planar term.
    let reciprocal = reduce::sum(&[modes, planar]);
    let self_energy = -squares / (s * PI.sqrt());
    let total = reduce::sum(&[real, reciprocal, self_energy]);
    if ![real, reciprocal, self_energy, total]
        .iter()
        .all(|x| x.is_finite())
    {
        return Err(invalid("ewald.arithmetic", "nonfinite energy"));
    }
    let mut forces = Vec::with_capacity(charges.len());
    for f in force.as_slice().chunks_exact(3) {
        ctx.check_cancelled()?;
        if !f.iter().all(|x| x.is_finite()) {
            return Err(invalid("ewald.arithmetic", "nonfinite force"));
        }
        forces.push([f[0], f[1], f[2]]);
    }
    Ok(Calculation {
        boundary: Boundary::Slab,
        crystal_hash,
        charges: charges.to_vec(),
        settings,
        components: Components {
            real: Energy::hartree(real),
            reciprocal: Energy::hartree(reciprocal),
            self_correction: Energy::hartree(self_energy),
            background: Energy::hartree(0.0),
            total: Energy::hartree(total),
        },
        forces,
        // No cell derivative is implemented for this boundary; none is reported.
        stress: None,
        work,
        // No truncation bound is derived for this boundary; none is reported.
        truncation_bound: Err(super::bound::SLAB_REFUSAL),
    })
}

#[allow(clippy::too_many_arguments)] // Shared admitted workspaces and explicit finite-sum controls.
fn real_sum(
    ctx: &Ctx,
    plane: &Plane,
    p: &[[f64; 3]],
    q: &[f64],
    s: Settings,
    b: [i32; 2],
    force: &mut SlotAccumulator,
    work: &mut Work,
) -> Result<f64> {
    let mut energy = SlotAccumulator::new(256);
    let mut trial = 0_usize;
    for i in 0..q.len() {
        for j in i..q.len() {
            let delta = [p[i][0] - p[j][0], p[i][1] - p[j][1]];
            let height = p[i][2] - p[j][2];
            for x in -b[0]..=b[0] {
                for y in -b[1]..=b[1] {
                    ctx.check_cancelled()?;
                    let slot = trial % 256;
                    trial = (trial + 1) % 256;
                    if i == j && [x, y] == [0; 2] {
                        continue;
                    }
                    let along = [delta[0] + f64::from(x), delta[1] + f64::from(y)];
                    let r: [f64; 3] = std::array::from_fn(|k| {
                        (along[0] * plane.a[0][k] + along[1] * plane.a[1][k])
                            + height * plane.normal[k]
                    });
                    let distance = norm(r);
                    if !distance.is_finite() {
                        return Err(invalid("cell.cartesian", "unrepresentable image distance"));
                    }
                    if distance > s.real_cutoff.as_bohr() {
                        continue;
                    }
                    if distance < 1e-12 {
                        return Err(invalid(
                            "ewald.sites",
                            "coincident or unresolved periodic sites (distance below 1e-12 Bohr)",
                        ));
                    }
                    let (potential, radial_force) =
                        screened_radial(distance, s.screening_length.as_bohr());
                    let pair = q[i] * q[j];
                    energy.add(
                        slot,
                        if i == j {
                            0.5 * pair * potential
                        } else {
                            pair * potential
                        },
                    );
                    work.real_terms += 1;
                    if i != j {
                        let scale = pair * radial_force;
                        for (axis, rv) in r.into_iter().enumerate() {
                            force.add(3 * i + axis, scale * rv);
                            force.add(3 * j + axis, -scale * rv);
                        }
                    }
                }
            }
        }
    }
    Ok(energy.total())
}

#[allow(clippy::too_many_arguments)] // Reuse admitted storage; no per-mode field allocations.
fn reciprocal_sum(
    ctx: &Ctx,
    plane: &Plane,
    p: &[[f64; 3]],
    q: &[f64],
    squares: f64,
    s: Settings,
    b: [i32; 2],
    force: &mut SlotAccumulator,
    work: &mut Work,
) -> Result<f64> {
    let mut energy = SlotAccumulator::new(256);
    let mut term = 0_usize;
    let width = s.screening_length.as_bohr();
    for x in -b[0]..=b[0] {
        for y in -b[1]..=b[1] {
            ctx.check_cancelled()?;
            if [x, y] == [0; 2] {
                continue;
            }
            let m = [x, y].map(f64::from);
            let h: [f64; 3] = std::array::from_fn(|k| m[0] * plane.g[0][k] + m[1] * plane.g[1][k]);
            let h2 = dot(h, h);
            if h2 > 2.0 * s.reciprocal_cutoff.as_hartree() {
                continue;
            }
            if h2 == 0.0 {
                return Err(invalid(
                    "ewald.reciprocal",
                    "unresolved nonzero reciprocal vector",
                ));
            }
            let length = h2.sqrt();
            let scale = PI / (plane.area * length);
            // Self pairs have z = 0 and unit cosine: the bracket is 2 erfc(h/(2 alpha)).
            energy.add(term, scale * erfc(0.5 * length * width) * squares);
            term = (term + 1) % 256;
            work.reciprocal_vectors += 1;
            for i in 0..q.len() {
                for j in i + 1..q.len() {
                    ctx.check_cancelled()?;
                    let turns = m[0] * (p[i][0] - p[j][0]) + m[1] * (p[i][1] - p[j][1]);
                    let (sin, cos) = (TAU * turns.rem_euclid(1.0)).sin_cos();
                    let (sum, difference) = planar_kernel(length, p[i][2] - p[j][2], width);
                    let pair = scale * q[i] * q[j];
                    energy.add(term, pair * cos * sum);
                    term = (term + 1) % 256;
                    let lateral = pair * sin * sum;
                    let vertical = -pair * cos * length * difference;
                    for (axis, (along, normal)) in h.into_iter().zip(plane.normal).enumerate() {
                        let value = lateral * along + vertical * normal;
                        force.add(3 * i + axis, value);
                        force.add(3 * j + axis, -value);
                    }
                }
            }
        }
    }
    Ok(energy.total())
}

// The h = 0 term: the interaction of the in-plane averaged (sheet) charges.
fn planar_sum(
    ctx: &Ctx,
    plane: &Plane,
    p: &[[f64; 3]],
    q: &[f64],
    squares: f64,
    width: f64,
    force: &mut SlotAccumulator,
) -> Result<f64> {
    let mut energy = SlotAccumulator::new(256);
    let scale = TAU / plane.area;
    // Self pairs have z = 0: -(pi/A) q_i^2 width/sqrt(pi).
    energy.add(0, -0.5 * scale * width / PI.sqrt() * squares);
    let mut term = 1_usize;
    for i in 0..q.len() {
        for j in i + 1..q.len() {
            ctx.check_cancelled()?;
            let (value, erf) = planar_zero(p[i][2] - p[j][2], width);
            let pair = scale * q[i] * q[j];
            energy.add(term, -pair * value);
            term = (term + 1) % 256;
            for (axis, normal) in plane.normal.into_iter().enumerate() {
                let value = pair * erf * normal;
                force.add(3 * i + axis, value);
                force.add(3 * j + axis, -value);
            }
        }
    }
    Ok(energy.total())
}

// Scalar-generic bracket of the h != 0 term and its odd partner:
//   sum        = e^{hz} erfc(h w/2 + z/w) + e^{-hz} erfc(h w/2 - z/w)
//   difference = e^{hz} erfc(h w/2 + z/w) - e^{-hz} erfc(h w/2 - z/w)
// with w the screening length. The Gaussian pieces of d(sum)/dz cancel exactly,
// leaving d(sum)/dz = h * difference.
fn planar_kernel<R: Real>(h: R, z: R, width: R) -> (R, R) {
    let half = h * width * R::from_f64(0.5);
    let t = z / width;
    let up = damped(h * z, half + t);
    let down = damped(-(h * z), half - t);
    (up + down, up - down)
}

// e^{exponent} erfc(argument) for the two arguments above. A positive exponent
// h|z| only ever meets argument x = h w/2 + |z|/w, and h|z| <= x^2/2. The native
// erfc is exactly zero from x = 28, so a nonzero factor implies an exponent
// below 392: the exponential cannot overflow, and a vanished factor is never
// multiplied by an infinite one. The dropped product is below e^{-x^2/2}; the
// factor in fact first vanishes near x = 27.2, so that is below 1e-160. From
// x of about 26.5 the erfc factor is subnormal and keeps only its leading
// digits; the product is then below 1e-150 and that loss is immaterial.
fn damped<R: Real>(exponent: R, argument: R) -> R {
    let tail = erfc(argument);
    if tail.value() == 0.0 {
        R::ZERO
    } else {
        exponent.exp() * tail
    }
}

// h = 0 pair function z erf(z/w) + w e^{-z^2/w^2}/sqrt(pi) and its z derivative
// erf(z/w), with w the screening length.
fn planar_zero<R: Real>(z: R, width: R) -> (R, R) {
    let t = z / width;
    let erf = R::ONE - erfc(t);
    (
        z * erf + width * (-(t * t)).exp() * R::from_f64(1.0 / PI.sqrt()),
        erf,
    )
}

fn images(b: [i32; 2]) -> Result<u64> {
    b.into_iter()
        .try_fold(1_u64, |v, n| {
            v.checked_mul((2 * i64::from(n) + 1).unsigned_abs())
        })
        .ok_or_else(|| unsupported("image box size overflow"))
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_tensor::dual::Dual;

    #[test]
    fn planar_kernels_match_native_dual_derivatives() {
        for width in [0.6, 1.0, 1.7] {
            for z in [-3.1, -0.4, 0.0, 0.25, 1.3, 4.0] {
                for h in [0.2, 1.1, 3.0, 7.5] {
                    let (sum, difference) = planar_kernel(h, z, width);
                    let (dual, _) =
                        planar_kernel(Dual::constant(h), Dual::variable(z), Dual::constant(width));
                    assert_eq!(dual.value.to_bits(), sum.to_bits());
                    let expected = h * difference;
                    assert!(
                        (dual.derivative - expected).abs() <= 2e-12 * dual.value.abs().max(1.0),
                        "h={h} z={z} width={width}: {} != {expected}",
                        dual.derivative
                    );
                }
                let (value, erf) = planar_zero(z, width);
                let (dual, _) = planar_zero(Dual::variable(z), Dual::constant(width));
                assert_eq!(dual.value.to_bits(), value.to_bits());
                assert!((dual.derivative - erf).abs() <= 2e-14);
            }
        }
    }

    #[test]
    fn planar_bracket_is_even_and_reduces_to_its_flat_and_far_limits() {
        for (h, z, width) in [(0.7, 1.9, 1.0), (2.3, 0.6, 0.8), (5.0, 3.0, 1.4)] {
            let (sum, difference) = planar_kernel(h, z, width);
            let (mirror, odd) = planar_kernel(h, -z, width);
            assert_eq!(sum.to_bits(), mirror.to_bits());
            assert_eq!(difference.to_bits(), (-odd).to_bits());
        }
        // Coplanar pair: 2 erfc(h w/2), with no force along the normal.
        let (sum, difference) = planar_kernel(1.3, 0.0, 0.9);
        assert_eq!(sum.to_bits(), (2.0 * erfc(0.5 * 1.3 * 0.9)).to_bits());
        assert_eq!(difference.to_bits(), 0.0_f64.to_bits());
        // Far beyond the screening width the bracket is the bare 2D Fourier
        // kernel 2 e^{-h|z|} of the Coulomb interaction, and the h = 0 function
        // is |z|.
        let (sum, _) = planar_kernel(0.4, 30.0, 1.0);
        assert!((sum - 2.0 * (-12.0_f64).exp()).abs() <= 1e-14 * sum);
        let (value, erf) = planar_zero(-30.0, 1.0);
        assert!((value - 30.0).abs() <= 1e-13);
        assert!((erf + 1.0).abs() <= 1e-15);
    }

    #[test]
    fn bracket_is_largest_for_a_coplanar_pair_and_falls_with_height() {
        // The bracket is, up to a positive factor, the convolution along z of a
        // Gaussian with e^{-h|z|}: even and decreasing in |z|. So no height
        // exceeds the coplanar value 2 erfc(h w/2), and the reciprocal cutoff a
        // flat sheet needs is enough for a slab of any thickness.
        for width in [0.5, 1.0, 1.9] {
            for h in [0.05, 0.4, 1.3, 4.0, 9.0] {
                let flat = 2.0 * erfc(0.5 * h * width);
                let mut previous = flat;
                for step in 1..=400 {
                    let z = 0.05 * f64::from(step);
                    let (sum, difference) = planar_kernel(h, z, width);
                    assert!((0.0..=flat).contains(&sum), "h={h} z={z} width={width}");
                    assert!(sum <= previous * (1.0 + 1e-12), "h={h} z={z} width={width}");
                    assert!(difference <= 1e-12 * sum, "h={h} z={z} width={width}");
                    previous = sum;
                }
            }
        }
    }

    #[test]
    fn growing_exponential_never_overflows_and_follows_its_asymptote() {
        // e^{hz} erfc(x), x = h w/2 + z/w, against the large-x expansion
        // e^{hz - x^2}/(x sqrt(pi)) (1 - 1/(2x^2) + 3/(4x^4) - 15/(8x^6)).
        let asymptote = |h: f64, z: f64, width: f64| {
            let x = 0.5 * h * width + z / width;
            let series = 1.0 - 0.5 / x.powi(2) + 0.75 / x.powi(4) - 1.875 / x.powi(6);
            (
                (h * z - x * x).exp() / (x * PI.sqrt()) * series,
                damped(h * z, x),
            )
        };
        for (h, z, width) in [(20.0, 15.0, 1.0), (12.0, 9.0, 0.5), (26.0, 13.0, 1.0)] {
            let (expected, actual) = asymptote(h, z, width);
            assert!(expected > 0.0 && actual.is_finite());
            assert!(
                (actual - expected).abs() <= 1e-9 * expected,
                "{actual} != {expected}"
            );
        }
        // At x = 27 the erfc factor is subnormal and carries only its leading
        // digits. The product is below 1e-150 there, so the loss is far beneath
        // the resolution of any sum it enters; it is bounded, not hidden.
        let (expected, actual) = asymptote(30.0, 12.0, 1.0);
        assert!(expected > 0.0 && expected < 1e-150);
        assert!((actual - expected).abs() <= 1e-4 * expected);
        // Where e^{hz} alone is infinite the factor has already vanished, and the
        // whole bracket stays finite instead of producing inf * 0.
        assert!((60.0_f64 * 30.0).exp().is_infinite());
        for (h, z) in [(60.0, 30.0), (60.0, -30.0), (1e3, 1e3), (1e-3, 1e6)] {
            let (sum, difference) = planar_kernel(h, z, 1.0);
            assert!(sum.is_finite() && difference.is_finite(), "h={h} z={z}");
            assert!((0.0..=2.0).contains(&sum));
        }
        // The largest exponent that can meet a nonzero factor is finite.
        assert!(erfc(28.0_f64) == 0.0 && (0.5 * 28.0_f64 * 28.0).exp().is_finite());
        // The factor first vanishes near 27.2, not at 28, and stays zero beyond.
        // The product dropped there is at most e^{-x^2/2}/(x sqrt(pi)) at the
        // last argument with a nonzero factor: below 1e-160, but far above the
        // e^{-392} that a first zero at 28 would give.
        let mut last = 26.0_f64;
        while erfc(last + 1.0 / 64.0) != 0.0 {
            last += 1.0 / 64.0;
        }
        assert!((27.0..28.0).contains(&last), "{last}");
        for step in 1..=256 {
            assert_eq!(
                erfc(last + f64::from(step) / 64.0).to_bits(),
                0.0_f64.to_bits()
            );
        }
        let dropped = (-0.5 * last * last).exp() / (last * PI.sqrt());
        assert!(
            dropped < 1e-160 && dropped > (-392.0_f64).exp(),
            "{last} {dropped:e}"
        );
    }

    #[test]
    fn in_plane_reciprocal_basis_is_dual_to_the_periodic_vectors_only() {
        use crate::Site;
        use qemicore_common::units::Length;
        let ctx = Ctx::new();
        let lattice = Lattice::new(
            [[4., 0.3, -0.2], [1.1, 3.7, 0.4], [-1.2, 1.4, 5.3]].map(|v| v.map(Length::bohr)),
        )
        .unwrap();
        for periodic in [
            [true, true, false],
            [true, false, true],
            [false, true, true],
        ] {
            let site = Site {
                z: 1,
                fractional: [0.2, 0.3, 0.4],
            };
            let crystal = Crystal::new(&ctx, lattice, periodic, vec![site]).unwrap();
            let p = plane(&crystal).unwrap();
            let v = lattice.vectors_bohr();
            for i in 0..2 {
                for j in 0..2 {
                    let expected = if i == j { TAU } else { 0.0 };
                    assert!((dot(p.a[i], p.g[j]) - expected).abs() < 1e-13);
                }
                // In the plane. The 3D reciprocal vector of the same axis is
                // instead normal to the open vector: it is this vector plus a
                // normal component fixed by the tilt of the open vector, and the
                // two differ whenever the open vector leans along this axis.
                assert!(dot(p.g[i], p.normal).abs() < 1e-14);
                let direction = cross(p.a[1 - i], v[p.open]);
                let bulk = direction.map(|x| TAU * x / dot(p.a[i], direction));
                assert!(dot(bulk, v[p.open]).abs() < 1e-13);
                assert!(p.tilt[i].abs() > 0.1);
                assert!((dot(p.g[i], v[p.open]) - TAU * p.tilt[i]).abs() < 1e-13);
                assert!((dot(bulk, p.normal) + TAU * p.tilt[i] / p.height).abs() < 1e-13);
            }
            assert!((norm(p.normal) - 1.0).abs() < 1e-15);
            assert!((p.area * p.height.abs() - lattice.volume_bohr3()).abs() < 1e-12);
            // The located frame reproduces the Cartesian site up to in-plane
            // lattice translations.
            let located = locate(&p, site.fractional).unwrap();
            let cartesian = lattice.cartesian(site.fractional).unwrap();
            let rebuilt: [f64; 3] = std::array::from_fn(|k| {
                located[0] * p.a[0][k] + located[1] * p.a[1][k] + located[2] * p.normal[k]
            });
            let offset = [
                cartesian.x - rebuilt[0],
                cartesian.y - rebuilt[1],
                cartesian.z - rebuilt[2],
            ];
            assert!(dot(offset, p.normal).abs() < 1e-13);
            for g in p.g {
                let turns = dot(offset, g) / TAU;
                assert!((turns - turns.round()).abs() < 1e-13);
            }
        }
    }
}
