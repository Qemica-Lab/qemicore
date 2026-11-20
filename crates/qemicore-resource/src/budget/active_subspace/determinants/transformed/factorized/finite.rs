//! Shared centered-square expansion; ordered arithmetic preserves SF evidence.
use super::{Active, Ctx, I, Matrix, Result, invalid};

pub(super) struct Branch {
    pub entries: Vec<I>,
    pub weight: I,
    pub trace: I,
}

pub(super) struct Parts {
    pub scalar: f64,
    pub one_body: f64,
    pub two_body: f64,
    pub total: f64,
}

pub(super) fn compare(
    ctx: &Ctx,
    reference: Active<'_>,
    branches: &[Branch],
    restoration: I,
    stages: [&str; 2],
) -> Result<Parts> {
    // Positional branches include every reference factor, even discarded ones.
    if branches.len() != reference.factors.len() + 1 {
        return Err(invalid("finite operator branch/reference count mismatch"));
    }
    let scalar = scalar(branches, restoration)?.minus(I::point(reference.scalar_ha))?;
    let one_body = one_body(ctx, reference.one_body, branches, stages[0])?;
    let two_body = two_body(
        ctx,
        reference.factors,
        reference.one_body.rows(),
        branches,
        stages[1],
    )?;
    let scalar = absolute(scalar);
    let total = I::point(scalar)
        .plus(I::point(one_body))?
        .plus(I::point(two_body))?
        .hi;
    Ok(Parts {
        scalar,
        one_body,
        two_body,
        total,
    })
}

fn scalar(branches: &[Branch], restored: I) -> Result<I> {
    let mut value = restored.minus(branches[0].weight.times(branches[0].trace)?)?;
    for branch in &branches[1..] {
        value = value.plus(
            branch.weight.times(
                branch
                    .trace
                    .squared()?
                    .times(I::point(2.))?
                    .minus(I::point(1.))?,
            )?,
        )?;
    }
    Ok(value)
}

fn one_body(ctx: &Ctx, h: &Matrix<f64>, branches: &[Branch], name: &str) -> Result<f64> {
    let n = h.rows();
    let mut norm = I::ZERO;
    for p in 0..n {
        stage(ctx, name)?;
        for q in 0..n {
            let index = p * n + q;
            let mut actual = branches[0].weight.times(branches[0].entries[index])?;
            for branch in &branches[1..] {
                let mut square = I::ZERO;
                for r in 0..n {
                    square =
                        square.plus(branch.entries[p * n + r].times(branch.entries[r * n + q])?)?;
                }
                let centered = square.minus(
                    branch
                        .trace
                        .times(branch.entries[index])?
                        .times(I::point(2.))?,
                )?;
                actual = actual.plus(branch.weight.times(centered)?.times(I::point(2.))?)?;
            }
            norm = norm.plus(I::point(absolute(actual.minus(I::point(h.get(p, q)))?)))?;
        }
    }
    Ok(norm.times(I::point(2.))?.hi)
}

fn two_body(
    ctx: &Ctx,
    factors: &[Matrix<f64>],
    n: usize,
    branches: &[Branch],
    name: &str,
) -> Result<f64> {
    let mut norm = I::ZERO;
    for pq in 0..n * n {
        stage(ctx, name)?;
        for rs in 0..n * n {
            let mut delta = I::ZERO;
            for (factor, branch) in factors.iter().zip(&branches[1..]) {
                let actual = branch
                    .weight
                    .times(branch.entries[pq])?
                    .times(branch.entries[rs])?
                    .times(I::point(4.))?;
                let original = I::point(factor.get(pq / n, pq % n))
                    .times(I::point(factor.get(rs / n, rs % n)))?;
                delta = delta.plus(actual.minus(original)?)?;
            }
            norm = norm.plus(I::point(absolute(delta)))?;
        }
    }
    Ok(norm.times(I::point(2.))?.hi)
}

fn absolute(value: I) -> f64 {
    value.lo.abs().max(value.hi.abs())
}

pub(super) fn stage(ctx: &Ctx, name: &str) -> Result<()> {
    ctx.child(name).progress(None, None, None);
    ctx.check_cancelled()
}

pub(super) fn integer(value: u128) -> Result<I> {
    let mut out = I::ZERO;
    for shift in [96, 64, 32, 0] {
        let digit = u32::try_from((value >> shift) & u128::from(u32::MAX))
            .map_err(|_| invalid("finite-table integer digit overflow"))?;
        out = out
            .times(I::point(4_294_967_296.))?
            .plus(I::point(f64::from(digit)))?;
    }
    Ok(out)
}

pub(super) fn ratio(numerator: u128, denominator: u128) -> Result<I> {
    if denominator == 0 || numerator > denominator {
        return Err(invalid("invalid finite-table probability"));
    }
    integer(numerator)?.over(integer(denominator)?)
}
