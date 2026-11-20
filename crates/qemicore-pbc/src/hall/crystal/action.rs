//! Unique site permutations, integer image lifts and complete element-site orbits.
#[cfg(test)]
mod tests;

use super::{Settings, exhausted};
use crate::{
    Crystal, Lattice,
    crystal::admit,
    hall::{Entry, ExactOperation},
    lattice::invalid,
    symmetry,
};
use qemicore_common::{Result, ctx::Ctx, units::Length};
use qemicore_tensor::workspace::Reservation;
use std::collections::{BTreeMap, BTreeSet};

pub(in crate::hall) struct Orbit {
    pub representative: usize,
    pub size: usize,
}

pub(in crate::hall) use crate::symmetry::lifted::SiteImage;
#[derive(Clone, Copy)]
pub(in crate::hall) struct Limits {
    pub tolerance: Length,
    pub max_site_tests: u64,
    pub max_permutation_products: u64,
}
pub(in crate::hall) struct Action<'a> {
    pub images: Vec<SiteImage>,
    pub orbits: Vec<Orbit>,
    pub site_tests: u64,
    pub products: u64,
    pub residual: f64,
    _storage: Reservation<'a>,
}

pub(super) fn run<'a>(
    ctx: &'a Ctx,
    crystal: &Crystal,
    reference: &Entry<'_>,
    settings: Settings,
) -> Result<Action<'a>> {
    build(
        ctx,
        crystal,
        reference,
        Limits {
            tolerance: settings.cartesian_tolerance,
            max_site_tests: settings.max_site_tests,
            max_permutation_products: settings.max_permutation_products,
        },
    )
}

pub(in crate::hall) fn build<'a>(
    ctx: &'a Ctx,
    crystal: &Crystal,
    reference: &Entry<'_>,
    settings: Limits,
) -> Result<Action<'a>> {
    // Shared by exact assignment and the noisy fitter: tolerance/image guards
    // must not depend on the caller having already validated the metric.
    if crystal.periodic() != [true; 3] {
        return Err(invalid(
            "hall.crystal.action",
            "reference action requires a bulk cell",
        ));
    }
    symmetry::validate_group(ctx, crystal, &[], settings.tolerance)?;
    let n = crystal.sites().len();
    let m = reference.operations().len();
    let site_tests = bound(m, n, n)?;
    let products = bound(m, m, n)?;
    if site_tests > settings.max_site_tests {
        return Err(exhausted("unique site-map work ceiling"));
    }
    if products > settings.max_permutation_products {
        return Err(exhausted("permutation-composition work ceiling"));
    }
    let count = n
        .checked_mul(m)
        .and_then(|v| n.checked_mul(16).and_then(|s| v.checked_add(s)))
        .ok_or_else(|| exhausted("permutation storage overflow"))?;
    let storage = admit(ctx, count, 32)?;
    let (permutations, residual) =
        permutations(ctx, crystal, reference, settings.tolerance.as_bohr())?;
    check_composition(ctx, reference, &permutations, n)?;
    let mut orbits = Vec::with_capacity(n);
    for i in 0..n {
        ctx.check_cancelled()?;
        let targets: BTreeSet<_> = (0..m).map(|op| permutations[op * n + i].target).collect();
        if !targets.contains(&i) {
            return Err(invalid(
                "hall.crystal.action",
                "identity does not fix its site",
            ));
        }
        let representative = *targets
            .first()
            .ok_or_else(|| invalid("hall.crystal.action", "empty orbit"))?;
        orbits.push(Orbit {
            representative,
            size: targets.len(),
        });
    }
    Ok(Action {
        images: permutations,
        orbits,
        site_tests,
        products,
        residual,
        _storage: storage,
    })
}

fn bound(a: usize, b: usize, c: usize) -> Result<u64> {
    u64::try_from(a)
        .ok()
        .and_then(|a| u64::try_from(b).ok().and_then(|b| a.checked_mul(b)))
        .and_then(|ab| u64::try_from(c).ok().and_then(|c| ab.checked_mul(c)))
        .ok_or_else(|| exhausted("site-action work bound overflow"))
}

fn permutations(
    ctx: &Ctx,
    crystal: &Crystal,
    reference: &Entry<'_>,
    tolerance: f64,
) -> Result<(Vec<SiteImage>, f64)> {
    let n = crystal.sites().len();
    let wrapped: Vec<_> = crystal
        .sites()
        .iter()
        .map(|s| {
            ctx.check_cancelled()?;
            Lattice::wrap(s.fractional, [true; 3])
        })
        .collect::<Result<_>>()?;
    let mut out = Vec::with_capacity(n * reference.operations().len());
    let mut used = vec![false; n];
    let mut residual = 0.0_f64;
    for op in reference.operations() {
        used.fill(false);
        for (i, source) in crystal.sites().iter().enumerate() {
            ctx.check_cancelled()?;
            let image: [f64; 3] = std::array::from_fn(|axis| {
                (f64::from(op.rotation[axis][0]) * wrapped[i][0]
                    + f64::from(op.rotation[axis][1]) * wrapped[i][1])
                    + f64::from(op.rotation[axis][2]) * wrapped[i][2]
                    + f64::from(op.translation_twelfths[axis]) / 12.
            });
            let mut matched = None;
            for (j, target) in crystal.sites().iter().enumerate() {
                ctx.check_cancelled()?;
                if source.z != target.z {
                    continue;
                }
                let diff = std::array::from_fn(|axis| {
                    let d = image[axis] - wrapped[j][axis];
                    d - d.round()
                });
                let displacement = crystal.lattice().cartesian(diff)?;
                let distance = displacement.x.hypot(displacement.y).hypot(displacement.z);
                if distance <= tolerance {
                    if matched.is_some() {
                        return Err(invalid(
                            "hall.crystal.action",
                            "ambiguous same-element site image",
                        ));
                    }
                    let mut shift = [0; 3];
                    for axis in 0..3 {
                        shift[axis] = image_shift(image[axis] - wrapped[j][axis])?;
                    }
                    matched = Some(SiteImage { target: j, shift });
                    residual = residual.max(distance);
                }
            }
            let mapping = matched.ok_or_else(|| {
                invalid("hall.crystal.action", "reference operation misses a site")
            })?;
            if used[mapping.target] {
                return Err(invalid(
                    "hall.crystal.action",
                    "reference operation is not bijective",
                ));
            }
            used[mapping.target] = true;
            out.push(mapping);
        }
    }
    Ok((out, residual))
}

pub(in crate::hall) fn image_shift(difference: f64) -> Result<i32> {
    // Loaded reference rotations have entries in -1..=1, translations in
    // [0,1), and both sites are wrapped. Thus the rounded difference is within
    // -4..=4. Keep this Hall-specific bound, using the shared checked conversion.
    symmetry::lifted::image_shift(difference, 4)
}

fn check_composition(
    ctx: &Ctx,
    reference: &Entry<'_>,
    permutations: &[SiteImage],
    n: usize,
) -> Result<()> {
    let indices: BTreeMap<_, _> = reference
        .operations()
        .iter()
        .copied()
        .enumerate()
        .map(|(i, op)| (op, i))
        .collect();
    for (ai, a) in reference.operations().iter().enumerate() {
        for (bi, b) in reference.operations().iter().enumerate() {
            ctx.check_cancelled()?;
            let product = ExactOperation {
                rotation: std::array::from_fn(|i| {
                    std::array::from_fn(|j| {
                        (0..3).map(|k| a.rotation[i][k] * b.rotation[k][j]).sum()
                    })
                }),
                translation_twelfths: std::array::from_fn(|i| {
                    (a.translation_twelfths[i]
                        + (0..3)
                            .map(|k| a.rotation[i][k] * b.translation_twelfths[k])
                            .sum::<i32>())
                    .rem_euclid(12)
                }),
            };
            let &ci = indices
                .get(&product)
                .ok_or_else(|| invalid("hall.crystal.action", "reference product is absent"))?;
            let carry_twelfths: [i64; 3] = std::array::from_fn(|axis| {
                i64::from(a.translation_twelfths[axis])
                    + (0..3)
                        .map(|j| {
                            i64::from(a.rotation[axis][j]) * i64::from(b.translation_twelfths[j])
                        })
                        .sum::<i64>()
                    - i64::from(product.translation_twelfths[axis])
            });
            for site in 0..n {
                ctx.check_cancelled()?;
                let b_image = permutations[bi * n + site];
                let a_image = permutations[ai * n + b_image.target];
                let c_image = permutations[ci * n + site];
                if a_image.target != c_image.target {
                    return Err(invalid(
                        "hall.crystal.action",
                        "site permutations do not represent the reference group",
                    ));
                }
                // Representatives compose modulo a lattice translation k:
                // t_a + R_a*t_b = t_c + k. The corresponding lifted site maps
                // must satisfy n_a,pi_b(i) + R_a*n_bi - n_ci = k, exactly.
                // i64 arithmetic safely covers all i32 lift values and the
                // catalogue's -1..=1 rotation entries (including test mutation).
                let shifts = symmetry::lifted::carry(
                    a.rotation,
                    a_image.shift.map(i64::from),
                    b_image.shift.map(i64::from),
                    c_image.shift.map(i64::from),
                )?;
                for (carry, shift) in carry_twelfths.iter().zip(shifts) {
                    if *carry != 12 * shift {
                        return Err(invalid(
                            "hall.crystal.action",
                            "periodic image lifts do not obey affine group composition",
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}
