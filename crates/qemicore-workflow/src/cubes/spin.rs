//! Actual spin-channel subtraction with independently retained parent funding.
use super::{Ctx, Field, Matrix, QError, Result, SpinDensity};

#[allow(clippy::float_cmp)] // Exact Hermiticity is the existing field sampler contract; signed zeros agree.
pub(super) fn validate(
    ctx: &Ctx,
    n: usize,
    spin: Option<SpinDensity<'_>>,
    fields: &[Field],
) -> Result<()> {
    if !fields.contains(&Field::SpinDensity) {
        return Ok(());
    }
    ctx.check_cancelled()?;
    if let SpinDensity::Difference(matrix) = spin.ok_or_else(missing)? {
        if n == 0 || matrix.rows() != n || matrix.cols() != n {
            return Err(invalid());
        }
        for i in 0..n {
            ctx.check_cancelled()?;
            for j in 0..n {
                let value = matrix.get(i, j);
                if !value.is_finite() || value != matrix.get(j, i) {
                    return Err(invalid());
                }
            }
        }
    }
    Ok(())
}

#[derive(Debug)]
pub(crate) struct SpinDifference {
    pub density: Matrix<f64>,
    // Drop the matrix before releasing its allowance.
    _memory: Ctx,
}

impl SpinDifference {
    #[allow(clippy::float_cmp)] // Reject asymmetric inputs, with no tolerance or silent repair.
    pub(crate) fn new(ctx: &Ctx, alpha: &Matrix<f64>, beta: &Matrix<f64>) -> Result<Self> {
        ctx.check_cancelled()?;
        let n = alpha.rows();
        if n == 0 || alpha.cols() != n || beta.rows() != n || beta.cols() != n {
            return Err(invalid());
        }
        let memory = ctx.reserve_memory(Self::workspace_bytes(n)?)?;
        let mut density = Matrix::zeros(n, n);
        for i in 0..n {
            ctx.check_cancelled()?;
            for j in 0..n {
                let a = alpha.get(i, j);
                let b = beta.get(i, j);
                if !a.is_finite() || !b.is_finite() || a != alpha.get(j, i) || b != beta.get(j, i) {
                    return Err(invalid());
                }
                let value = a - b;
                if !value.is_finite() {
                    return Err(QError::Numeric {
                        operation: "spin-density cube".into(),
                        message: "nonfinite alpha-minus-beta density".into(),
                    });
                }
                density.set(i, j, value);
            }
        }
        ctx.check_cancelled()?;
        Ok(Self {
            density,
            _memory: memory,
        })
    }

    pub(crate) fn workspace_bytes(n: usize) -> Result<u64> {
        n.checked_mul(n)
            .and_then(|v| v.checked_mul(8))
            .and_then(|v| v.checked_add(256))
            .filter(|v| isize::try_from(*v).is_ok())
            .and_then(|v| u64::try_from(v).ok())
            .ok_or_else(invalid)
    }
}

pub(super) fn missing() -> QError {
    QError::InvalidInput {
        field: "task.cubes".into(),
        message: "spin-density needs an explicit closed-shell or alpha-minus-beta density source"
            .into(),
    }
}

fn invalid() -> QError {
    QError::InvalidInput {
        field: "cube.spin_density".into(),
        message: "spin densities must have matching nonempty, finite, symmetric shapes and checked storage".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn difference_has_exact_parent_funding_and_releases_on_failure() {
        let alpha = Matrix::identity(2);
        let beta = Matrix::zeros(2, 2);
        let bytes = SpinDifference::workspace_bytes(2).unwrap();
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            SpinDifference::new(&short, &alpha, &beta)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
        let root = Ctx::new().with_memory_limit(bytes);
        let held = root.reserve_memory(1).unwrap();
        assert_eq!(
            SpinDifference::new(&root, &alpha, &beta)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        drop(held);
        let difference = SpinDifference::new(&root, &alpha, &beta).unwrap();
        assert_eq!(difference.density, alpha);
        assert_eq!(root.memory().used(), bytes);
        drop(difference);
        for value in [f64::NAN, f64::INFINITY, 0.1] {
            let mut broken = beta.clone();
            broken.set(0, 1, value);
            assert_eq!(
                SpinDifference::new(&root, &alpha, &broken)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
            assert_eq!(root.memory().used(), 0);
        }
        let mut large = alpha.clone();
        let mut negative = beta.clone();
        large.set(0, 0, f64::MAX);
        negative.set(0, 0, -f64::MAX);
        assert_eq!(
            SpinDifference::new(&root, &large, &negative)
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
        assert_eq!(root.memory().used(), 0);
        root.cancel_token().cancel();
        assert_eq!(
            SpinDifference::new(&root, &alpha, &beta)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(root.memory().used(), 0);
    }
}
