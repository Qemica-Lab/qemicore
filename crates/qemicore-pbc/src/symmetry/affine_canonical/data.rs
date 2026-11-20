//! Full translation lattice and point quotient of one faithful resolved group.
use super::{PointOperation, exhausted, failure, math};
use crate::{
    primitive,
    symmetry::{Operation, lifted},
};
use qemicore_common::{Result, ctx::Ctx};

#[derive(Debug)]
pub(super) struct Data {
    pub numerator: [[i64; 3]; 3],
    pub index: u32,
    pub coordinates: [[i64; 3]; 3],
    pub supplied_to_canonical: [[i64; 3]; 3],
    pub translations: Vec<[i64; 3]>,
    pub lifted_translations: Vec<[i64; 3]>,
    pub kernel: Vec<usize>,
    pub points: Vec<PointOperation>,
    pub point_indices: Vec<usize>,
    pub denominator: u32,
    pub pair_tests: u64,
}

pub(super) fn build(
    ctx: &Ctx,
    supplied_basis: [[i64; 3]; 3],
    supplied_index: u32,
    rotations: &[[[i32; 3]; 3]],
    resolution: &lifted::Resolution<'_>,
) -> Result<Data> {
    ctx.check_cancelled()?;
    math::frame(supplied_basis, supplied_index)?;
    let m = rotations.len();
    let denominator = resolution.denominator();
    if m == 0
        || m > lifted::MAX_ORDER
        || usize::try_from(denominator).ok() != Some(m)
        || resolution.translation_numerators().len() != m
    {
        return Err(failure("inconsistent resolved group dimensions"));
    }
    let mut translations = Vec::with_capacity(m);
    let mut lifted_translations = Vec::with_capacity(m);
    for &n in resolution.translation_numerators() {
        ctx.check_cancelled()?;
        lifted_translations.push(n);
        translations.push(n.map(|v| v.rem_euclid(i64::from(denominator))));
    }
    let pair_tests = faithful(ctx, rotations, &translations)?;
    let mut kernel = Vec::with_capacity(m);
    for (g, rotation) in rotations.iter().enumerate() {
        ctx.check_cancelled()?;
        if *rotation == Operation::IDENTITY.rotation {
            kernel.push(g);
        }
    }
    let q = u32::try_from(kernel.len()).map_err(|_| exhausted("kernel order overflow"))?;
    if q == 0 || !denominator.is_multiple_of(q) {
        return Err(failure("invalid translation kernel order"));
    }
    let kernel_basis = kernel_basis(ctx, &translations, &kernel, denominator, q)?;
    let mut rows = math::narrow_matrix(math::product(
        kernel_basis.map(|r| r.map(i128::from)),
        supplied_basis.map(|r| r.map(i128::from)),
    )?)?;
    let numerator = primitive::hermite(ctx, &mut rows)?;
    let index = q
        .checked_mul(supplied_index)
        .ok_or_else(|| exhausted("full translation index overflow"))?;
    let coordinates = math::frame(numerator, index)?;
    let transform = math::quotient(
        math::product(
            coordinates.map(|r| r.map(i128::from)),
            math::transpose(supplied_basis.map(|r| r.map(i128::from))),
        )?,
        i128::from(supplied_index),
    )?;
    if math::determinant(transform)? != i128::from(q) {
        return Err(failure("supplied-to-full index mismatch"));
    }
    let inverse = math::transpose(math::cofactor(transform)?);
    math::inverse_identities(transform, inverse, i128::from(q))?;
    let supplied_to_canonical = math::narrow_matrix(transform)?;
    let transformed = transform_operations(
        ctx,
        rotations,
        &translations,
        transform,
        inverse,
        q,
        denominator,
    )?;
    for &g in &kernel {
        ctx.check_cancelled()?;
        if transformed[g].rotation != math::ID || transformed[g].numerator != [0; 3] {
            return Err(failure(
                "kernel is not trivial in the full translation lattice",
            ));
        }
    }
    let (points, point_indices) = quotient(
        ctx,
        transformed,
        usize::try_from(q).map_err(|_| exhausted("kernel size overflow"))?,
    )?;
    Ok(Data {
        numerator,
        index,
        coordinates,
        supplied_to_canonical,
        translations,
        lifted_translations,
        kernel,
        points,
        point_indices,
        denominator,
        pair_tests,
    })
}

fn faithful(ctx: &Ctx, rotations: &[[[i32; 3]; 3]], translations: &[[i64; 3]]) -> Result<u64> {
    let child = ctx.child("pairs");
    let mut pairs = 0_u64;
    for (second, rotation) in rotations.iter().enumerate() {
        for (first, previous) in rotations.iter().enumerate().take(second) {
            child.check_cancelled()?;
            pairs = pairs
                .checked_add(1)
                .ok_or_else(|| exhausted("pair count overflow"))?;
            child.progress(Some(pairs), None, None);
            child.check_cancelled()?;
            if rotation == previous && translations[first] == translations[second] {
                return Err(failure("nonfaithful affine group"));
            }
        }
    }
    Ok(pairs)
}

fn kernel_basis(
    ctx: &Ctx,
    translations: &[[i64; 3]],
    kernel: &[usize],
    denominator: u32,
    order: u32,
) -> Result<[[i64; 3]; 3]> {
    let child = ctx.child("kernel");
    let q = i64::from(order);
    let mut rows = Vec::with_capacity(kernel.len() + 3);
    rows.extend([[q, 0, 0], [0, q, 0], [0, 0, q]]);
    for (step, &g) in kernel.iter().enumerate() {
        child.check_cancelled()?;
        let mut row = [0; 3];
        for (value, component) in row.iter_mut().zip(translations[g]) {
            *value = math::narrow(math::divide(
                math::mul(i128::from(component), i128::from(order))?,
                i128::from(denominator),
            )?)?;
        }
        rows.push(row);
        child.progress(
            Some(u64::try_from(step + 1).map_err(|_| exhausted("kernel progress overflow"))?),
            None,
            None,
        );
        child.check_cancelled()?;
    }
    let basis = primitive::hermite(&child, &mut rows)?;
    math::frame(basis, order)?;
    Ok(basis)
}

fn transform_operations(
    ctx: &Ctx,
    rotations: &[[[i32; 3]; 3]],
    translations: &[[i64; 3]],
    transform: math::Matrix,
    inverse: math::Matrix,
    order: u32,
    denominator: u32,
) -> Result<Vec<PointOperation>> {
    let child = ctx.child("operations");
    let mut out = Vec::with_capacity(rotations.len());
    for (g, rotation) in rotations.iter().enumerate() {
        child.check_cancelled()?;
        let right = math::product(transform, rotation.map(|r| r.map(i128::from)))?;
        let canonical = math::quotient(math::product(right, inverse)?, i128::from(order))?;
        if math::product(canonical, transform)? != right {
            return Err(failure("rotation commuting identity failed"));
        }
        let translated = math::vector(transform, translations[g])?;
        let mut numerator = [0; 3];
        for (value, component) in numerator.iter_mut().zip(translated) {
            *value = math::narrow(component.rem_euclid(i128::from(denominator)))?;
        }
        out.push(PointOperation {
            rotation: canonical,
            numerator,
            original_operation: g,
        });
        child.progress(
            Some(u64::try_from(g + 1).map_err(|_| exhausted("operation progress overflow"))?),
            None,
            None,
        );
        child.check_cancelled()?;
    }
    Ok(out)
}

fn quotient(
    ctx: &Ctx,
    mut operations: Vec<PointOperation>,
    kernel: usize,
) -> Result<(Vec<PointOperation>, Vec<usize>)> {
    let m = operations.len();
    operations.sort_unstable_by(|a, b| {
        a.rotation
            .cmp(&b.rotation)
            .then(a.original_operation.cmp(&b.original_operation))
    });
    ctx.check_cancelled()?;
    let mut points: Vec<PointOperation> = Vec::with_capacity(m);
    let mut mapping = vec![usize::MAX; m];
    let mut count = 0;
    for operation in operations {
        ctx.check_cancelled()?;
        if let Some(previous) = points.last().filter(|p| p.rotation == operation.rotation) {
            if previous.numerator != operation.numerator {
                return Err(failure(
                    "equal rotations have unequal full-lattice residues",
                ));
            }
            count += 1;
        } else {
            if !points.is_empty() && count != kernel {
                return Err(failure("inconsistent rotation coset size"));
            }
            count = 1;
            points.push(operation);
        }
        mapping[operation.original_operation] = points.len() - 1;
    }
    if count != kernel
        || points.len().checked_mul(kernel) != Some(m)
        || mapping.contains(&usize::MAX)
    {
        return Err(failure("incomplete point quotient"));
    }
    Ok((points, mapping))
}
