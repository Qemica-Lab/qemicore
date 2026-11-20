use super::{Ctx, I, Matrix, Result};

#[cfg(test)]
mod tests;

fn contract<const R: usize>(
    ctx: &Ctx,
    values: &[I],
    dims: &mut [usize; R],
    axis: usize,
    c: &Matrix<f64>,
) -> Result<Vec<I>> {
    let stride: usize = dims[axis + 1..].iter().product();
    let a = dims[axis];
    let n = c.cols();
    dims[axis] = n;
    let size = dims.iter().product();
    let mut result = vec![I::ZERO; size];
    for (index, slot) in result.iter_mut().enumerate() {
        if index.is_multiple_of(256) {
            ctx.check_cancelled()?;
        }
        let p = (index / stride) % n;
        let base = index / (stride * n) * (stride * a) + index % stride;
        for mu in 0..a {
            *slot = slot.plus(values[base + mu * stride].times(I::point(c.get(mu, p)))?)?;
        }
    }
    Ok(result)
}

fn intersection(a: I, b: I) -> Result<I> {
    let value = I {
        lo: a.lo.max(b.lo),
        hi: a.hi.min(b.hi),
    };
    if value.lo > value.hi {
        return Err(super::super::super::numeric(
            "disjoint transformed symmetry enclosures",
        ));
    }
    Ok(value)
}

pub(super) fn indices(n: usize, p: usize, q: usize, r: usize, s: usize) -> [usize; 8] {
    let at = |a, b, c, d| ((a * n + b) * n + c) * n + d;
    [
        at(p, q, r, s),
        at(q, p, r, s),
        at(p, q, s, r),
        at(q, p, s, r),
        at(r, s, p, q),
        at(s, r, p, q),
        at(r, s, q, p),
        at(s, r, q, p),
    ]
}

type Endpoints = (Matrix<f64>, Matrix<f64>, Vec<f64>, Vec<f64>);
pub(super) fn one(
    ctx: &Ctx,
    h: &Matrix<f64>,
    c: &Matrix<f64>,
) -> Result<(Matrix<f64>, Matrix<f64>)> {
    let (a, n) = (h.rows(), c.cols());
    let mut one = Vec::with_capacity(a * a);
    for p in 0..a {
        for q in 0..a {
            one.push(I::point(h.get(p, q)));
        }
    }
    let mut dims = [a; 2];
    for axis in 0..2 {
        ctx.child("orbital_bound_one_body")
            .progress(Some(axis as u64), None, None);
        ctx.check_cancelled()?;
        one = contract(ctx, &one, &mut dims, axis, c)?;
    }
    let (mut lo, mut hi) = (Matrix::square(n), Matrix::square(n));
    for p in 0..n {
        for q in 0..n {
            let v = intersection(one[p * n + q], one[q * n + p])?;
            lo.set(p, q, v.lo);
            hi.set(p, q, v.hi);
        }
    }
    Ok((lo, hi))
}

pub(super) fn build(ctx: &Ctx, h: &Matrix<f64>, g: &[f64], c: &Matrix<f64>) -> Result<Endpoints> {
    let (a, n) = (h.rows(), c.cols());
    let (lo, hi) = one(ctx, h, c)?;
    let mut two: Vec<_> = g.iter().copied().map(I::point).collect();
    let mut dims = [a; 4];
    for axis in 0..4 {
        ctx.child("orbital_bound_two_body")
            .progress(Some(axis as u64), None, None);
        ctx.check_cancelled()?;
        two = contract(ctx, &two, &mut dims, axis, c)?;
    }
    let (mut lg, mut ug) = (vec![0.; n.pow(4)], vec![0.; n.pow(4)]);
    for p in 0..n {
        ctx.child("orbital_bound_symmetry")
            .progress(Some(p as u64), None, None);
        ctx.check_cancelled()?;
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    let orbit = indices(n, p, q, r, s);
                    let mut value = two[orbit[0]];
                    for &i in &orbit[1..] {
                        value = intersection(value, two[i])?;
                    }
                    lg[orbit[0]] = value.lo;
                    ug[orbit[0]] = value.hi;
                }
            }
        }
    }
    Ok((lo, hi, lg, ug))
}
