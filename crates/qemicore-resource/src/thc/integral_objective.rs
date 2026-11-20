//! Full ordered-pair ERI residual without a four-index tensor.
//!
//! In pair coordinates let B=A Y be reconstructed factors and R=W-B. Then
//! E=WW^T-BB^T=BR^T+RB^T+RR^T. With H=B^T B, K=R^T R and C=B^T R,
//! ||E||² = 2 tr(HK)+2 tr(C²)+4 tr(CK)+tr(K²).
//! This uses explicit residual factors, avoiding ||V||²-||Vfit||² cancellation.
//! For half the squared loss, dF/dB=-2 E B and E B=R H+W C^T.
//! The usual symmetric orbital-product chain rule gives the leaf gradient.
//! At the linear least-squares solution A^T R=0, dF/dY=0, so the envelope
//! theorem permits the same fixed-Y partial derivative for variable projection.

use super::{numeric, synthesize};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, dual::Real, reduce};

pub(super) fn workspace_bytes(n: usize, l: usize) -> Result<u64> {
    let pairs = n.checked_mul(n).ok_or_else(numeric)?;
    let count = pairs
        .checked_mul(l)
        .and_then(|v| v.checked_mul(4))
        .and_then(|v| {
            l.checked_mul(l)
                .and_then(|a| a.checked_mul(16))
                .and_then(|a| v.checked_add(a))
        })
        .and_then(|v| pairs.checked_mul(4).and_then(|a| v.checked_add(a)))
        .and_then(|v| l.checked_mul(64).and_then(|a| v.checked_add(a)))
        .ok_or_else(numeric)?;
    let bytes = count
        .checked_mul(8)
        .filter(|v| isize::try_from(*v).is_ok())
        .ok_or_else(numeric)?;
    u64::try_from(bytes).map_err(|_| numeric())
}

pub(super) fn target_norm(ctx: &Ctx, vectors: &[Matrix<f64>], scale: f64) -> Result<f64> {
    let l = vectors.len();
    let mut squares = vec![0.0; l * l];
    let mut terms = vec![0.0; vectors[0].as_slice().len()];
    for a in 0..l {
        for b in 0..l {
            ctx.check_cancelled()?;
            for (i, term) in terms.iter_mut().enumerate() {
                *term = (vectors[a].as_slice()[i] / scale) * (vectors[b].as_slice()[i] / scale);
            }
            let gram = reduce::sum(&terms);
            squares[a * l + b] = gram * gram;
        }
    }
    let norm = reduce::sum(&squares);
    if !norm.is_finite() {
        return Err(numeric());
    }
    Ok(norm)
}

struct Grams<R: Real> {
    fitted: Matrix<R>,
    residual: Matrix<R>,
    cross: Matrix<R>,
}

fn grams<R: Real>(ctx: &Ctx, b: &[Matrix<R>], r: &[Matrix<R>]) -> Result<Grams<R>> {
    let l = b.len();
    let mut h = Matrix::zeros(l, l);
    let mut k = Matrix::zeros(l, l);
    let mut c = Matrix::zeros(l, l);
    for i in 0..l {
        ctx.check_cancelled()?;
        for j in 0..l {
            h.set(i, j, reduce::dot_real(b[i].as_slice(), b[j].as_slice()));
            k.set(i, j, reduce::dot_real(r[i].as_slice(), r[j].as_slice()));
            c.set(i, j, reduce::dot_real(b[i].as_slice(), r[j].as_slice()));
        }
    }
    Ok(Grams {
        fitted: h,
        residual: k,
        cross: c,
    })
}

pub(super) fn loss_gradient<R: Real>(
    ctx: &Ctx,
    vectors: &[Matrix<f64>],
    x: &Matrix<R>,
    y: &Matrix<R>,
    scale: f64,
    norm: f64,
) -> Result<(R, Matrix<R>)> {
    let (n, l) = (x.rows(), vectors.len());
    let mut fitted = Vec::with_capacity(l);
    let mut residual = Vec::with_capacity(l);
    for (index, w) in vectors.iter().enumerate() {
        let b = synthesize(ctx, x, y.column(index))?;
        let mut r = Matrix::zeros(n, n);
        for p in 0..n {
            ctx.check_cancelled()?;
            for q in 0..n {
                r.set(p, q, R::from_f64(w.get(p, q) / scale) - b.get(p, q));
            }
        }
        fitted.push(b);
        residual.push(r);
    }
    let gram = grams(ctx, &fitted, &residual)?;
    let denominator = if norm == 0.0 { 1.0 } else { norm };
    let mut losses = Vec::with_capacity(l * l);
    for i in 0..l {
        ctx.check_cancelled()?;
        for j in 0..l {
            let h = gram.fitted.get(i, j);
            let k = gram.residual.get(i, j);
            let c = gram.cross.get(i, j);
            losses.push(
                (R::from_f64(2.0) * h * k
                    + R::from_f64(2.0) * c * gram.cross.get(j, i)
                    + R::from_f64(4.0) * c * k
                    + k * k)
                    * R::from_f64(0.5 / denominator),
            );
        }
    }
    let gradient = leaf_gradient(ctx, vectors, x, y, &residual, &gram, (scale, denominator))?;
    Ok((reduce::sum_real(&losses), gradient))
}

#[cfg(test)]
mod tests;

fn leaf_gradient<R: Real>(
    ctx: &Ctx,
    vectors: &[Matrix<f64>],
    x: &Matrix<R>,
    y: &Matrix<R>,
    residual: &[Matrix<R>],
    gram: &Grams<R>,
    scales: (f64, f64),
) -> Result<Matrix<R>> {
    let (n, m, l) = (x.rows(), x.cols(), vectors.len());
    let (scale, denominator) = scales;
    let mut gradient = Matrix::zeros(n, m);
    let mut eb = Matrix::zeros(n, n);
    let mut terms = vec![R::ZERO; l];
    let mut row_terms = vec![R::ZERO; n];
    for a in 0..l {
        for p in 0..n {
            ctx.check_cancelled()?;
            for q in 0..n {
                for (b, term) in terms.iter_mut().enumerate() {
                    *term = residual[b].get(p, q) * gram.fitted.get(b, a)
                        + R::from_f64(vectors[b].get(p, q) / scale) * gram.cross.get(a, b);
                }
                eb.set(p, q, reduce::sum_real(&terms));
            }
        }
        for mu in 0..m {
            ctx.check_cancelled()?;
            for p in 0..n {
                for (q, term) in row_terms.iter_mut().enumerate() {
                    *term = (eb.get(p, q) + eb.get(q, p)) * x.get(q, mu);
                }
                gradient.set(
                    p,
                    mu,
                    gradient.get(p, mu)
                        - R::from_f64(2.0 / denominator)
                            * y.get(mu, a)
                            * reduce::sum_real(&row_terms),
                );
            }
        }
    }
    Ok(gradient)
}
