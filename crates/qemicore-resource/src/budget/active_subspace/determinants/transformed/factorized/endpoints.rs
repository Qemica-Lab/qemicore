use super::{Ctx, I, Matrix, Result, Source, invalid};

#[cfg(test)]
mod tests;

pub(super) struct Transformed {
    pub lo: Matrix<f64>,
    pub hi: Matrix<f64>,
    pub lg: Vec<f64>,
    pub ug: Vec<f64>,
    pub pairs: Vec<(Matrix<f64>, Matrix<f64>)>,
}

#[allow(clippy::float_cmp)] // Exact factor inputs; tolerance repair would change the operator.
pub(super) fn validate(
    ctx: &Ctx,
    h: &Matrix<f64>,
    factors: &[Matrix<f64>],
    n: usize,
) -> Result<()> {
    for matrix in std::iter::once(h).chain(factors) {
        ctx.child("factor_bound_validate")
            .progress(None, None, None);
        ctx.check_cancelled()?;
        if matrix.rows() != n || matrix.cols() != n || !matrix.all_finite() {
            return Err(invalid(
                "factor inputs must be finite square matrices of the declared size",
            ));
        }
        for p in 0..n {
            for q in 0..p {
                if matrix.get(p, q) != matrix.get(q, p) {
                    return Err(invalid(
                        "factor inputs require exact symmetry without repair",
                    ));
                }
            }
        }
    }
    Ok(())
}

pub(super) fn transform(ctx: &Ctx, source: Source<'_>) -> Result<Transformed> {
    let (lo, hi) = super::super::contractions::one(ctx, source.one_body, source.coefficients)?;
    let mut pairs = Vec::with_capacity(source.factors.len());
    for (l, factor) in source.factors.iter().enumerate() {
        ctx.child("factor_bound_transform")
            .progress(Some(l as u64), None, None);
        ctx.check_cancelled()?;
        pairs.push(super::super::contractions::one(
            ctx,
            factor,
            source.coefficients,
        )?);
    }
    let (lg, ug) = products(
        ctx,
        "factor_bound_products",
        source.coefficients.cols(),
        pairs.len(),
        |l, p, q| I {
            lo: pairs[l].0.get(p, q),
            hi: pairs[l].1.get(p, q),
        },
    )?;
    Ok(Transformed {
        lo,
        hi,
        lg,
        ug,
        pairs,
    })
}

pub(super) fn actual(ctx: &Ctx, factors: &[Matrix<f64>], n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    products(
        ctx,
        "factor_bound_actual_products",
        n,
        factors.len(),
        |l, p, q| I::point(factors[l].get(p, q)),
    )
}

fn products(
    ctx: &Ctx,
    stage: &'static str,
    n: usize,
    rank: usize,
    pair: impl Fn(usize, usize, usize) -> I,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let (mut lo, mut hi) = (vec![0.; n.pow(4)], vec![0.; n.pow(4)]);
    for p in 0..n {
        ctx.child(stage).progress(Some(p as u64), None, None);
        ctx.check_cancelled()?;
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    let orbit = super::super::contractions::indices(n, p, q, r, s);
                    if orbit.iter().any(|&i| i < orbit[0]) {
                        continue;
                    }
                    let mut value = I::ZERO;
                    for l in 0..rank {
                        if l.is_multiple_of(64) {
                            ctx.check_cancelled()?;
                        }
                        value = value.plus(pair(l, p, q).times(pair(l, r, s))?)?;
                    }
                    for i in orbit {
                        lo[i] = value.lo;
                        hi[i] = value.hi;
                    }
                }
            }
        }
    }
    Ok((lo, hi))
}
