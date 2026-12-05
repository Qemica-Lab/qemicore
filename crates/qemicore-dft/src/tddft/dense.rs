//! `A + B` and `A − B` as dense matrices, for validation only.
//!
//! The production solvers never form these. This builds them the slow way —
//! one operator application per occupied–virtual pair — so that a test, or a
//! reader who distrusts an iterative answer, can diagonalize the matrix the
//! Davidson solve claims to have diagonalized, and can see how symmetric the
//! operator actually is. It is refused above [`DENSE_CEILING`] pairs.

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, linalg, workspace::Reservation};

use super::davidson::{spectral_power, symmetric_part};
use super::operator::Operator;
use super::{Reference, Spin};

/// Most occupied–virtual pairs the dense builder accepts.
pub const DENSE_CEILING: usize = 512;

/// The two response matrices, indexed as the amplitude vectors are.
#[derive(Debug, Clone)]
pub struct Matrices {
    /// `A + B`, symmetrized.
    pub plus: Matrix<f64>,
    /// `A − B`, symmetrized.
    pub minus: Matrix<f64>,
    /// Largest `|M_pq − M_qp|` over both matrices before symmetrization: what
    /// the operators' own asymmetry (quadrature, screening) amounts to.
    pub asymmetry: f64,
}

fn symmetrized(columns: &[Vec<f64>], asymmetry: &mut f64) -> Matrix<f64> {
    let n = columns.len();
    let mut out = Matrix::zeros(n, n);
    for (p, column) in columns.iter().enumerate() {
        for (q, other) in columns.iter().enumerate().take(p + 1) {
            let (upper, lower) = (column[q], other[p]);
            *asymmetry = asymmetry.max((upper - lower).abs());
            let value = 0.5 * (upper + lower);
            out.set(p, q, value);
            out.set(q, p, value);
        }
    }
    out
}

/// Build `A + B` and `A − B` by applying the operators to every unit vector.
///
/// # Errors
/// Refuses more than [`DENSE_CEILING`] occupied–virtual pairs and a workspace
/// the memory budget cannot hold; propagates operator failures and
/// cancellation.
pub fn matrices(ctx: &Ctx, reference: &Reference<'_>, spin: Spin) -> Result<Matrices> {
    let dimension = reference.dimension();
    if dimension > DENSE_CEILING {
        return Err(QError::Unsupported {
            what: format!(
                "dense response matrices over {dimension} occupied-virtual pairs (ceiling \
                 {DENSE_CEILING})"
            ),
            hint: Some("use the iterative solvers; the dense builder is for validation".into()),
        });
    }
    let bytes = (dimension as u64) * (dimension as u64) * 4 * 8;
    let _memory = Reservation::new(ctx, bytes)?;
    let operator = Operator::new(reference, spin);
    let mut plus = Vec::with_capacity(dimension);
    let mut minus = Vec::with_capacity(dimension);
    let mut unit = vec![0.0; dimension];
    for index in 0..dimension {
        ctx.check_cancelled()?;
        unit[index] = 1.0;
        let (mut p, mut m) = operator.both_many(ctx, std::slice::from_ref(&unit))?;
        let missing = || QError::Internal {
            location: "tddft.dense".into(),
            message: "a product of one vector returned no image".into(),
        };
        plus.push(p.pop().ok_or_else(missing)?);
        minus.push(m.pop().ok_or_else(missing)?);
        unit[index] = 0.0;
    }
    let mut asymmetry = 0.0;
    Ok(Matrices {
        plus: symmetrized(&plus, &mut asymmetry),
        minus: symmetrized(&minus, &mut asymmetry),
        asymmetry,
    })
}

impl Matrices {
    /// Every Tamm–Dancoff excitation energy: the eigenvalues of
    /// `A = ½[(A+B) + (A−B)]`, ascending.
    ///
    /// # Errors
    /// Propagates eigensolver failure and cancellation.
    pub fn tamm_dancoff_energies(&self, ctx: &Ctx) -> Result<Vec<f64>> {
        let sum = self.plus.axpy(1.0, &self.minus)?;
        let a = Matrix::zeros(sum.rows(), sum.cols()).axpy(0.5, &sum)?;
        Ok(linalg::eigh(ctx, &a)?.0)
    }

    /// Every `ω²` of the full problem, ascending: the eigenvalues of
    /// `(A−B)^{1/2}(A+B)(A−B)^{1/2}`. A non-positive entry is an imaginary
    /// root — an unstable reference — and is returned as it is, not hidden.
    ///
    /// # Errors
    /// Returns [`QError::ScfUnstable`] when `A − B` itself is not positive
    /// definite, since the form does not then exist; propagates eigensolver
    /// failure and cancellation.
    pub fn squared_energies(&self, ctx: &Ctx) -> Result<Vec<f64>> {
        let (weights, frame) = linalg::eigh(ctx, &self.minus)?;
        if weights.first().is_some_and(|w| *w <= 0.0) {
            return Err(QError::ScfUnstable {
                kind: "imaginary-rotation (A-B)".into(),
                lowest_eigenvalue: weights[0],
            });
        }
        let half = spectral_power(&weights, &frame, 0.5)?;
        let hermitian = symmetric_part(&half.matmul(&self.plus)?.matmul(&half)?);
        Ok(linalg::eigh(ctx, &hermitian)?.0)
    }
}
