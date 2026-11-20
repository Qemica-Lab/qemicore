//! Normal ordering of symmetrized products of independent rank-one occupations.
use super::{Active, Ctx, I, Result, finite, invalid};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Parts {
    pub scalar: f64,
    pub one_body: f64,
    pub two_body: f64,
    pub total: f64,
}

pub(super) fn run(
    ctx: &Ctx,
    reference: Active<'_>,
    one_body: &[Vec<I>],
    leaves: &[Vec<I>],
    weights: &[I],
    restoration: I,
) -> Result<Parts> {
    let n = reference.one_body.rows();
    let rank = leaves.len();
    if one_body.len() != n
        || weights.len() != n + rank * (rank + 1) / 2
        || one_body.iter().chain(leaves).any(|p| p.len() != n * n)
    {
        return Err(invalid("THC enclosed projector/weight layout mismatch"));
    }
    // Each exact-unit projector has trace one, regardless of overlap with others.
    let mut scalar = restoration;
    for &weight in &weights[..n] {
        scalar = scalar.minus(weight)?;
    }
    for &weight in &weights[n..] {
        scalar = scalar.plus(weight)?;
    }
    let scalar = absolute(scalar.minus(I::point(reference.scalar_ha))?);
    let mut one = I::ZERO;
    for p in 0..n {
        finite::stage(ctx, "thc_enclosure_one_body")?;
        for q in 0..n {
            let mut actual = I::ZERO;
            for (orbital, &weight) in one_body.iter().zip(weights) {
                actual = actual.plus(weight.times(orbital[p * n + q])?)?;
            }
            let mut k = n;
            for mu in 0..rank {
                for nu in mu..rank {
                    let a = &leaves[mu];
                    let b = &leaves[nu];
                    let term = if mu == nu {
                        // P^2=P exactly. Do not lose that identity by multiplying endpoints.
                        I::ZERO.minus(a[p * n + q])?
                    } else {
                        let mut product = I::ZERO;
                        for r in 0..n {
                            product = product.plus(
                                a[p * n + r]
                                    .times(b[r * n + q])?
                                    .plus(b[p * n + r].times(a[r * n + q])?)?,
                            )?;
                        }
                        product
                            .times(I::point(0.5))?
                            .minus(a[p * n + q])?
                            .minus(b[p * n + q])?
                    };
                    actual = actual.plus(weights[k].times(term)?)?;
                    k += 1;
                }
            }
            one = one.plus(I::point(absolute(
                actual.minus(I::point(reference.one_body.get(p, q)))?,
            )))?;
        }
    }
    let two_body = two_body(ctx, reference, leaves, &weights[n..])?;
    let one_body = one.times(I::point(2.))?.hi;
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

fn two_body(ctx: &Ctx, reference: Active<'_>, leaves: &[Vec<I>], weights: &[I]) -> Result<f64> {
    let n = reference.one_body.rows();
    let mut norm = I::ZERO;
    for pq in 0..n * n {
        finite::stage(ctx, "thc_enclosure_two_body")?;
        for rs in 0..n * n {
            let mut delta = I::ZERO;
            let mut k = 0;
            for mu in 0..leaves.len() {
                for nu in mu..leaves.len() {
                    // H has 1/2 g a†a†aa: the symmetrized product therefore
                    // contributes c(P_pq Q_rs + Q_pq P_rs), including mu=nu.
                    let product = leaves[mu][pq]
                        .times(leaves[nu][rs])?
                        .plus(leaves[nu][pq].times(leaves[mu][rs])?)?;
                    delta = delta.plus(weights[k].times(product)?)?;
                    k += 1;
                }
            }
            for factor in reference.factors {
                delta = delta.minus(
                    I::point(factor.get(pq / n, pq % n))
                        .times(I::point(factor.get(rs / n, rs % n)))?,
                )?;
            }
            norm = norm.plus(I::point(absolute(delta)))?;
        }
    }
    Ok(norm.times(I::point(2.))?.hi)
}

fn absolute(value: I) -> f64 {
    value.lo.abs().max(value.hi.abs())
}
