use super::{Form, Limits, Work, charge, exhausted, failure, math};
use crate::{crystal::admit, symmetry::affine_canonical::data::Data};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::workspace::Reservation;

#[derive(Clone, Copy)]
pub(super) struct Input<'a> {
    pub data: &'a Data,
    pub rotations: &'a [[[i32; 3]; 3]],
    pub basis: [[i64; 3]; 3],
    pub index: u32,
}
impl<'a> Input<'a> {
    pub(super) fn of_form(form: &'a Form<'_, '_>) -> Self {
        Self {
            data: &form.data,
            rotations: form.rotations(),
            basis: form.candidates().numerator(),
            index: form.candidates().multiplicity(),
        }
    }
}

#[derive(Debug)]
pub(super) struct Frame {
    matrix: math::Matrix,
    inverse: math::Matrix,
    cosets: u32,
    lattice_index: u32,
}
impl Frame {
    pub(super) fn new(source: Input<'_>, target: Input<'_>) -> Result<Option<Self>> {
        for input in [source, target] {
            if input.rotations.is_empty()
                || input.rotations.len() > 384
                || usize::try_from(input.data.denominator).ok() != Some(input.rotations.len())
                || input.data.points.is_empty()
            {
                return Err(failure("inconsistent canonical dimensions"));
            }
            math::frame(input.basis, input.index)?;
            if math::frame(input.data.numerator, input.data.index)? != input.data.coordinates {
                return Err(failure("inconsistent canonical coordinate transform"));
            }
        }
        let target_coordinates = target.data.coordinates.map(|r| r.map(i128::from));
        let inclusion = math::product(
            target_coordinates,
            math::transpose(source.data.numerator.map(|r| r.map(i128::from))),
        )?;
        let divisor = i128::from(source.data.index);
        if inclusion.iter().flatten().any(|v| v % divisor != 0) {
            return Ok(None);
        }
        let inclusion = math::quotient(inclusion, divisor)?;
        let lattice_index = math::divide(i128::from(target.data.index), divisor)?;
        if lattice_index <= 0 || math::determinant(inclusion)? != lattice_index {
            return Err(failure("full lattice index identity"));
        }
        let matrix = math::quotient(
            math::product(
                target_coordinates,
                math::transpose(source.basis.map(|r| r.map(i128::from))),
            )?,
            i128::from(source.index),
        )?;
        let cosets = math::divide(i128::from(target.data.index), i128::from(source.index))?;
        if cosets <= 0 || math::determinant(matrix)? != cosets {
            return Err(failure("supplied lattice quotient identity"));
        }
        let inverse = math::transpose(math::cofactor(matrix)?);
        math::inverse_identities(matrix, inverse, cosets)?;
        Ok(Some(Self {
            matrix,
            inverse,
            cosets: u32::try_from(cosets).map_err(|_| exhausted("coset index conversion"))?,
            lattice_index: u32::try_from(lattice_index)
                .map_err(|_| exhausted("lattice index conversion"))?,
        }))
    }
}

#[derive(Debug)]
pub(super) struct Expanded<'ctx> {
    pub rotations: Vec<[[i32; 3]; 3]>,
    pub numerators: Vec<[i64; 3]>,
    pub denominator: u32,
    pub group_index: u64,
    _storage: Reservation<'ctx>,
}

pub(super) fn run<'ctx>(
    ctx: &'ctx Ctx,
    source: Input<'_>,
    target: Input<'_>,
    frame: &Frame,
    limits: Limits,
    work: &mut Work,
) -> Result<Option<Expanded<'ctx>>> {
    ctx.check_cancelled()?;
    let q = usize::try_from(frame.cosets).map_err(|_| exhausted("coset count conversion"))?;
    let p = source.data.points.len();
    let count = q
        .checked_mul(p)
        .ok_or_else(|| exhausted("expansion count overflow"))?;
    let total = u64::try_from(count).map_err(|_| exhausted("expansion count conversion"))?;
    if u64::from(frame.cosets) > limits.max_cosets
        || total > limits.max_expanded_operations
        || count > limits.origin.max_target_operations
    {
        return Err(exhausted("coset/expanded-operation ceiling"));
    }
    let denominator = math::mul(
        i128::from(frame.cosets),
        i128::from(target.data.denominator),
    )?;
    let denominator =
        u32::try_from(denominator).map_err(|_| exhausted("expanded denominator exceeds u32"))?;
    let units = q
        .checked_add(p)
        .and_then(|v| v.checked_add(count))
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| exhausted("transport scratch count overflow"))?;
    let storage = admit(ctx, units, 128)?;
    let Some(matches) = match_rotations(ctx, source, target, frame.matrix, limits, work)? else {
        return Ok(None);
    };
    if !target.data.points.len().is_multiple_of(p) {
        return Err(failure("contained point order does not divide target"));
    }
    let point_index = u64::try_from(target.data.points.len() / p)
        .map_err(|_| exhausted("point index conversion"))?;
    let group_index = u64::from(frame.lattice_index)
        .checked_mul(point_index)
        .ok_or_else(|| exhausted("group index overflow"))?;
    let cosets = cosets(ctx, frame, limits.max_coset_pair_tests, work)?;
    let mut out = Expanded {
        rotations: Vec::with_capacity(count),
        numerators: Vec::with_capacity(count),
        denominator,
        group_index,
        _storage: storage,
    };
    expand(
        ctx,
        (source, target),
        frame,
        &matches,
        &cosets,
        &mut out,
        work,
    )?;
    if work.expanded_operations != total {
        return Err(failure("incomplete target expansion"));
    }
    Ok(Some(out))
}

fn match_rotations(
    ctx: &Ctx,
    source: Input<'_>,
    target: Input<'_>,
    matrix: math::Matrix,
    limits: Limits,
    work: &mut Work,
) -> Result<Option<Vec<usize>>> {
    let child = ctx.child("rotations");
    let mut matches = Vec::with_capacity(source.data.points.len());
    for point in &source.data.points {
        child.check_cancelled()?;
        let rotation = source
            .rotations
            .get(point.original_operation)
            .ok_or_else(|| failure("missing source point representative"))?;
        if rotation.iter().flatten().any(|v| v.unsigned_abs() > 1024) {
            return Err(failure("source supplied rotation exceeds matcher domain"));
        }
        let right = math::product(matrix, rotation.map(|r| r.map(i128::from)))?;
        let mut matched = None;
        for (index, target) in target.data.points.iter().enumerate() {
            child.check_cancelled()?;
            charge(&mut work.rotation_tests, limits.max_rotation_tests)?;
            let equal = math::product(target.rotation, matrix)? == right;
            child.progress(Some(work.rotation_tests), None, None);
            child.check_cancelled()?;
            if equal {
                matched = Some(index);
                break;
            }
        }
        let Some(index) = matched else {
            return Ok(None);
        };
        matches.push(index);
    }
    Ok(Some(matches))
}

fn cosets(ctx: &Ctx, frame: &Frame, ceiling: u64, work: &mut Work) -> Result<Vec<[i128; 3]>> {
    let child = ctx.child("cosets");
    let pairs = ctx.child("coset_pairs");
    let q = i128::from(frame.cosets);
    let count = usize::try_from(frame.cosets).map_err(|_| exhausted("coset count conversion"))?;
    let generators = math::transpose(frame.inverse).map(|r| r.map(|v| v.rem_euclid(q)));
    let mut out = Vec::with_capacity(count);
    out.push([0; 3]);
    let mut cursor = 0;
    while cursor < out.len() {
        child.check_cancelled()?;
        for generator in generators {
            child.check_cancelled()?;
            let mut candidate = [0; 3];
            for axis in 0..3 {
                candidate[axis] = math::add(out[cursor][axis], generator[axis])?.rem_euclid(q);
            }
            charge(&mut work.coset_generations, 3 * u64::from(frame.cosets))?;
            child.progress(Some(work.coset_generations), None, None);
            child.check_cancelled()?;
            let mut found = false;
            for old in &out {
                pairs.check_cancelled()?;
                charge(&mut work.coset_pair_tests, ceiling)?;
                let equal = *old == candidate;
                pairs.progress(Some(work.coset_pair_tests), None, None);
                pairs.check_cancelled()?;
                if equal {
                    found = true;
                    break;
                }
            }
            if !found {
                if out.len() == count {
                    return Err(failure("coset closure exceeds determinant"));
                }
                out.push(candidate);
            }
        }
        cursor += 1;
    }
    if out.len() != count || work.coset_generations != 3 * u64::from(frame.cosets) {
        return Err(failure("incomplete translation quotient"));
    }
    out.sort_unstable();
    child.check_cancelled()?;
    Ok(out)
}

fn expand(
    ctx: &Ctx,
    inputs: (Input<'_>, Input<'_>),
    frame: &Frame,
    matches: &[usize],
    cosets: &[[i128; 3]],
    out: &mut Expanded<'_>,
    work: &mut Work,
) -> Result<()> {
    let (source, target) = inputs;
    let child = ctx.child("expansion");
    let denominator = i128::from(out.denominator);
    for (point, &matched) in source.data.points.iter().zip(matches) {
        child.check_cancelled()?;
        let translated = math::vector(frame.inverse, target.data.points[matched].numerator)?;
        for coset in cosets {
            child.check_cancelled()?;
            let mut numerator = [0; 3];
            for axis in 0..3 {
                numerator[axis] = math::narrow(
                    math::add(
                        translated[axis],
                        math::mul(i128::from(target.data.denominator), coset[axis])?,
                    )?
                    .rem_euclid(denominator),
                )?;
            }
            out.rotations
                .push(source.rotations[point.original_operation]);
            out.numerators.push(numerator);
            work.expanded_operations = work
                .expanded_operations
                .checked_add(1)
                .ok_or_else(|| exhausted("expansion work overflow"))?;
            child.progress(Some(work.expanded_operations), None, None);
            child.check_cancelled()?;
        }
    }
    Ok(())
}
