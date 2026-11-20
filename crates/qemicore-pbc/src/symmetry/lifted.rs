//! Exact translation recovery from a supplied closed rotation/site-image action.
//!
//! This is an algebraic prerequisite for unknown-origin fitting, not a symmetry
//! search or physical validation. No lattice, coordinates, species or tolerance
//! enter this solver. Candidate discovery and final geometry checks are separate.
mod exact;
#[cfg(test)]
mod tests;

use crate::{crystal::admit, lattice::invalid, symmetry::Operation};
pub(super) use exact::validate_rotation;
pub(crate) use exact::{carry, image_shift};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::workspace::Reservation;
use std::collections::BTreeMap;

/// Version of the exact carry-average translation policy.
pub const METHOD: &str = "native-lifted-affine-resolution/1";
/// Maximum supplied group order, matching the cell-preserving symmetry domain.
pub const MAX_ORDER: usize = 384;
/// Maximum absolute integer rotation coefficient, including sheared frames.
pub const MAX_ROTATION_COEFFICIENT: u32 = 1024;

/// Image convention: `R_g*f_i+t_g = f_target+shift` for a chosen image branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SiteImage {
    /// Index of the target in the same ordered site set.
    pub target: usize,
    /// Integer lift; arbitrary i32 values are checked with wider arithmetic.
    pub shift: [i32; 3],
}

/// Exact rational translations and multiplication table in supplied group order.
/// Does not establish that any crystal realizes this action.
#[derive(Debug)]
pub struct Resolution<'ctx> {
    numerators: Vec<[i64; 3]>,
    denominator: u32,
    products: Vec<usize>,
    product_tests: u64,
    _storage: Reservation<'ctx>,
}

impl Resolution<'_> {
    /// Translation is numerator / denominator, without wrapping or origin shift.
    pub fn translation_numerators(&self) -> &[[i64; 3]] {
        &self.numerators
    }
    /// Common positive denominator equal to the group order; not reduced.
    pub fn denominator(&self) -> u32 {
        self.denominator
    }
    /// Row-major table: element at `g*m+h` is the index of `g` after `h`.
    pub fn products(&self) -> &[usize] {
        &self.products
    }
    /// Pair/site visits plus final rational-relation checks, `m*m*(2*n+1)`.
    pub fn product_tests(&self) -> u64 {
        self.product_tests
    }
}

/// Resolve translations for supplied rotations and operation-major site images.
///
/// Require identity, distinct rotation/permutation pairs and exact closure.
/// For every product `gh`, require the integer vector
/// `k(g,h)=n_g,pi_h(i)+R_g*n_h,i-n_gh,i` to be independent of site `i`.
/// Set `b_g=sum_h k(g,h)/m` and independently check every exact rational relation
/// `b_g+R_g*b_h-b_gh=k(g,h)`. These translations define the lifted affine action
/// at a particular algebraic origin; they need not match a nearby crystal's
/// origin. No coordinates are projected or physical symmetry claimed.
///
/// `site_count` is positive; images have length `rotations.len()*site_count`.
/// The explicit ceiling covers `m*m*(2*n+1)` pair/site and cochain checks;
/// initial permutation validation and ordered-map comparisons are additional.
/// Scratch admits `32*(m*n+n+16*m)+4096` bytes. Output retains a conservative
/// `32*(m*m+m)+4096` allowance, including construction-time carry storage.
///
/// # Errors
/// Refuses invalid sizes, nonunimodular/out-of-domain rotations, nonbijective or
/// duplicated actions, absent products/identity, site-dependent carries, integer
/// overflow, resource exhaustion and cancellation. Never returns partial output.
pub fn run<'ctx>(
    ctx: &'ctx Ctx,
    rotations: &[[[i32; 3]; 3]],
    images: &[SiteImage],
    site_count: usize,
    max_products: u64,
) -> Result<Resolution<'ctx>> {
    let child = ctx.child("symmetry/lifted");
    child.check_cancelled()?;
    let m = rotations.len();
    let n = site_count;
    if m == 0 || m > MAX_ORDER || n == 0 || m.checked_mul(n) != Some(images.len()) {
        return Err(invalid("symmetry.lifted", "invalid group/site dimensions"));
    }
    let product_tests = work(m, n)?;
    if product_tests > max_products {
        return Err(exhausted("pair/site product ceiling exceeded"));
    }
    let scratch = images
        .len()
        .checked_add(n)
        .and_then(|v| v.checked_add(m * 16))
        .ok_or_else(|| exhausted("scratch size overflow"))?;
    let _scratch = admit(ctx, scratch, 32)?;
    let storage = admit(ctx, m * m + m, 32)?;
    let indices = indices(&child, rotations, images, n)?;
    let (products, carries, numerators) = resolve(&child, rotations, images, n, &indices)?;
    let denominator = u32::try_from(m).map_err(|_| exhausted("group order overflow"))?;
    check_relations(
        &child,
        rotations,
        &products,
        &carries,
        &numerators,
        denominator,
    )?;
    child.progress(Some(1), None, Some(1.));
    child.check_cancelled()?;
    Ok(Resolution {
        numerators,
        denominator,
        products,
        product_tests,
        _storage: storage,
    })
}

type Indices = BTreeMap<([[i32; 3]; 3], Vec<usize>), usize>;
type Resolved = (Vec<usize>, Vec<[i64; 3]>, Vec<[i64; 3]>);

fn indices(
    ctx: &Ctx,
    rotations: &[[[i32; 3]; 3]],
    images: &[SiteImage],
    n: usize,
) -> Result<Indices> {
    let mut indices = BTreeMap::new();
    let mut used = vec![false; n];
    let mut identity = false;
    for (g, &rotation) in rotations.iter().enumerate() {
        ctx.check_cancelled()?;
        exact::validate_rotation(rotation)?;
        used.fill(false);
        let mut permutation = Vec::with_capacity(n);
        let mut fixed = true;
        for (i, image) in images[g * n..(g + 1) * n].iter().enumerate() {
            ctx.check_cancelled()?;
            if image.target >= n || used[image.target] {
                return Err(invalid("symmetry.lifted", "site map must be a permutation"));
            }
            used[image.target] = true;
            permutation.push(image.target);
            fixed &= image.target == i;
        }
        identity |= fixed && rotation == Operation::IDENTITY.rotation;
        if indices.insert((rotation, permutation), g).is_some() {
            return Err(invalid(
                "symmetry.lifted",
                "duplicate rotation/permutation pair",
            ));
        }
    }
    if !identity {
        return Err(invalid("symmetry.lifted", "identity action is absent"));
    }
    Ok(indices)
}

fn resolve(
    ctx: &Ctx,
    rotations: &[[[i32; 3]; 3]],
    images: &[SiteImage],
    n: usize,
    indices: &Indices,
) -> Result<Resolved> {
    let m = rotations.len();
    let mut products = Vec::with_capacity(m * m);
    let mut carries = Vec::with_capacity(m * m);
    let mut numerators = vec![[0_i64; 3]; m];
    let mut key = (Operation::IDENTITY.rotation, vec![0; n]);
    for (g, &rotation) in rotations.iter().enumerate() {
        for (h, &right) in rotations.iter().enumerate() {
            ctx.check_cancelled()?;
            key.0 = exact::multiply(rotation, right)?;
            for (i, target) in key.1.iter_mut().enumerate() {
                ctx.check_cancelled()?;
                *target = images[g * n + images[h * n + i].target].target;
            }
            let &gh = indices.get(&key).ok_or_else(|| {
                invalid("symmetry.lifted", "rotation/permutation product is absent")
            })?;
            let mut common = None;
            for i in 0..n {
                ctx.check_cancelled()?;
                let b = images[h * n + i];
                let a = images[g * n + b.target];
                let c = images[gh * n + i];
                let value = carry(
                    rotation,
                    a.shift.map(i64::from),
                    b.shift.map(i64::from),
                    c.shift.map(i64::from),
                )?;
                if common.is_some_and(|old| old != value) {
                    return Err(invalid("symmetry.lifted", "integer carry depends on site"));
                }
                common = Some(value);
            }
            let value = common.ok_or_else(|| invalid("symmetry.lifted", "empty site action"))?;
            for (sum, component) in numerators[g].iter_mut().zip(value) {
                *sum = sum
                    .checked_add(component)
                    .ok_or_else(|| exhausted("carry sum overflow"))?;
            }
            products.push(gh);
            carries.push(value);
        }
    }
    Ok((products, carries, numerators))
}

fn check_relations(
    ctx: &Ctx,
    rotations: &[[[i32; 3]; 3]],
    products: &[usize],
    carries: &[[i64; 3]],
    numerators: &[[i64; 3]],
    denominator: u32,
) -> Result<()> {
    let m = rotations.len();
    for (g, &rotation) in rotations.iter().enumerate() {
        for h in 0..m {
            ctx.check_cancelled()?;
            let gh = products[g * m + h];
            let actual = carry(rotation, numerators[g], numerators[h], numerators[gh])?;
            for (component, expected) in actual.into_iter().zip(carries[g * m + h]) {
                if Some(component) != expected.checked_mul(i64::from(denominator)) {
                    return Err(invalid(
                        "symmetry.lifted",
                        "exact rational translation relation failed",
                    ));
                }
            }
        }
    }
    Ok(())
}

fn work(m: usize, n: usize) -> Result<u64> {
    u64::try_from(n)
        .ok()
        .and_then(|n| n.checked_mul(2))
        .and_then(|n| n.checked_add(1))
        .and_then(|n| {
            u64::try_from(m)
                .ok()
                .and_then(|m| n.checked_mul(m)?.checked_mul(m))
        })
        .ok_or_else(|| exhausted("pair/site work overflow"))
}

fn exhausted(why: &str) -> QError {
    QError::Unsupported {
        what: format!("symmetry.lifted: {why}"),
        hint: Some(
            "supply a complete supported action and adequate explicit work/memory ceilings".into(),
        ),
    }
}
