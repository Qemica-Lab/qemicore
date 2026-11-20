//! Exact target point/kernel expansion in the first supplied primitive basis.
use super::{exhausted, failure};
use crate::{
    crystal::admit,
    symmetry::affine_canonical::{Form, PointOperation, math},
};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::workspace::Reservation;

#[derive(Clone, Copy)]
pub(super) struct Input<'a> {
    pub rotations: &'a [[[i32; 3]; 3]],
    pub translations: &'a [[i64; 3]],
    pub denominator: u32,
    pub kernel: &'a [usize],
    pub points: &'a [PointOperation],
    pub transform: [[i64; 3]; 3],
}

impl<'a> Input<'a> {
    pub(super) fn of_form(form: &'a Form<'_, '_>) -> Self {
        Self {
            rotations: form.rotations(),
            translations: form.translation_numerators(),
            denominator: form.denominator(),
            kernel: form.kernel_operations(),
            points: form.point_operations(),
            transform: form.supplied_to_canonical(),
        }
    }
}

#[derive(Debug)]
pub(super) struct Expanded<'ctx> {
    pub rotations: Vec<[[i32; 3]; 3]>,
    pub numerators: Vec<[i64; 3]>,
    pub denominator: u32,
    pub operations: u64,
    _storage: Reservation<'ctx>,
}

pub(super) fn run<'ctx>(
    ctx: &'ctx Ctx,
    source: Input<'_>,
    target: Input<'_>,
    ceiling: u64,
) -> Result<Expanded<'ctx>> {
    let child = ctx.child("expansion");
    child.check_cancelled()?;
    let m = source.rotations.len();
    let q = source.kernel.len();
    for input in [source, target] {
        if input.rotations.is_empty()
            || input.rotations.len() > 384
            || input.rotations.len() != input.translations.len()
            || usize::try_from(input.denominator).ok() != Some(input.rotations.len())
        {
            return Err(failure("inconsistent original operation dimensions"));
        }
    }
    if q == 0
        || !m.is_multiple_of(q)
        || source.points.len() != target.points.len()
        || target.points.len().checked_mul(q) != Some(m)
    {
        return Err(failure("inconsistent point/kernel dimensions"));
    }
    let count = u64::try_from(m).map_err(|_| exhausted("expansion size overflow"))?;
    if count > ceiling {
        return Err(exhausted("expanded-operation ceiling exceeded"));
    }
    let storage = admit(ctx, m + 1, 128)?;
    let transform = source.transform.map(|r| r.map(i128::from));
    let q = i128::try_from(q).map_err(|_| exhausted("kernel size overflow"))?;
    let inverse = math::transpose(math::cofactor(transform)?);
    if math::determinant(transform)? != q {
        return Err(failure("source transform determinant differs from kernel"));
    }
    math::inverse_identities(transform, inverse, q)?;
    let first = i128::from(source.denominator);
    let second = math::mul(q, i128::from(target.denominator))?;
    let denominator = common_denominator(first, second)?;
    if denominator > math::mul(first, i128::from(target.denominator))? {
        return Err(failure("expanded denominator exceeds group product bound"));
    }
    let first_scale = math::divide(denominator, first)?;
    let second_scale = math::divide(denominator, second)?;
    let mut out = Expanded {
        rotations: Vec::with_capacity(m),
        numerators: Vec::with_capacity(m),
        denominator: u32::try_from(denominator)
            .map_err(|_| exhausted("expanded denominator exceeds u32"))?,
        operations: 0,
        _storage: storage,
    };
    for (a, b) in source.points.iter().zip(target.points) {
        child.check_cancelled()?;
        let rotation = pull_rotation(source, a, b, transform, inverse, q)?;
        let translated = math::vector(inverse, b.numerator)?;
        for &kernel in source.kernel {
            child.check_cancelled()?;
            let base = source
                .translations
                .get(kernel)
                .ok_or_else(|| failure("missing source kernel operation"))?;
            let mut numerator = [0; 3];
            for axis in 0..3 {
                numerator[axis] = math::narrow(
                    math::add(
                        math::mul(translated[axis], second_scale)?,
                        math::mul(i128::from(base[axis]), first_scale)?,
                    )?
                    .rem_euclid(denominator),
                )?;
            }
            out.rotations.push(rotation);
            out.numerators.push(numerator);
            out.operations += 1;
            child.progress(Some(out.operations), None, None);
            child.check_cancelled()?;
        }
    }
    if out.operations != count {
        return Err(failure("actual expansion count differs"));
    }
    Ok(out)
}

fn pull_rotation(
    source: Input<'_>,
    a: &PointOperation,
    b: &PointOperation,
    transform: math::Matrix,
    inverse: math::Matrix,
    q: i128,
) -> Result<[[i32; 3]; 3]> {
    if a.rotation != b.rotation {
        return Err(failure("unmatched canonical rotation"));
    }
    let rotation = *source
        .rotations
        .get(a.original_operation)
        .ok_or_else(|| failure("missing original point representative"))?;
    if rotation.iter().flatten().any(|v| v.unsigned_abs() > 1024) {
        return Err(failure("original rotation exceeds matcher domain"));
    }
    let pulled = math::quotient(
        math::product(inverse, math::product(b.rotation, transform)?)?,
        q,
    )?;
    if pulled != rotation.map(|r| r.map(i128::from)) {
        return Err(failure(
            "pulled rotation differs from original representative",
        ));
    }
    Ok(rotation)
}

fn common_denominator(a: i128, b: i128) -> Result<i128> {
    if a <= 0 || b <= 0 {
        return Err(failure("nonpositive expansion denominator"));
    }
    let (mut x, mut y) = (a, b);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    math::mul(math::divide(a, x)?, b)
}
