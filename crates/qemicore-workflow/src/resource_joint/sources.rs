use super::invalid;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::dense::Matrix;

/// Joint families use the same explicitly Hermitian reference without changing
/// original caller matrices or retained providers. Storage includes small copies.
pub(crate) struct Sources {
    pub h: Matrix<f64>,
    pub corrected: Matrix<f64>,
    pub vectors: Vec<Matrix<f64>>,
    _storage: Ctx,
}

pub(super) fn bytes(n: usize, factors: usize) -> Result<u64> {
    let n = u64::try_from(n).map_err(|_| invalid("source dimension overflow"))?;
    let factors = u64::try_from(factors).map_err(|_| invalid("source count overflow"))?;
    n.checked_mul(n)
        .and_then(|v| v.checked_mul(8))
        .and_then(|v| v.checked_mul(factors.checked_add(2)?))
        .and_then(|v| {
            v.checked_add(factors.checked_mul(std::mem::size_of::<Matrix<f64>>() as u64)?)
        })
        .and_then(|v| v.checked_add(4096))
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("joint source storage overflow"))
}

impl Sources {
    pub(crate) fn new(
        ctx: &Ctx,
        h: &Matrix<f64>,
        t: &Matrix<f64>,
        v: &[Matrix<f64>],
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        let n = h.rows();
        let storage = ctx.reserve_memory(bytes(n, v.len())?)?;
        for m in std::iter::once(h).chain(std::iter::once(t)).chain(v) {
            ctx.check_cancelled()?;
            if m.rows() != n || m.cols() != n || !m.all_finite() || !m.is_symmetric(1e-10) {
                return Err(invalid(
                    "joint sources must be matching finite symmetric matrices",
                ));
            }
        }
        Ok(Self {
            h: project(ctx, h)?,
            corrected: project(ctx, t)?,
            vectors: v.iter().map(|v| project(ctx, v)).collect::<Result<_>>()?,
            _storage: storage,
        })
    }
}

fn project(ctx: &Ctx, m: &Matrix<f64>) -> Result<Matrix<f64>> {
    let mut out = Matrix::zeros(m.rows(), m.cols());
    for q in 0..m.cols() {
        ctx.check_cancelled()?;
        for p in 0..=q {
            let (a, b) = (m.get(p, q), m.get(q, p));
            let x = if a.to_bits() == b.to_bits() {
                a
            } else {
                0.5 * a + 0.5 * b
            };
            out.set(p, q, x);
            out.set(q, p, x);
        }
    }
    Ok(out)
}
