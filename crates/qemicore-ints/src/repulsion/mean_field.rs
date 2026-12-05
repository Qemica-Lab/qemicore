//! Preserve native dense/direct/fitted arithmetic at the shared trait boundary.
use super::{Orbitals, Repulsion};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{
    dense::Matrix,
    mean_field::{ResponseBlocks, SpinPair, TwoElectron},
    operator::matrix_bytes,
};

impl TwoElectron for Repulsion {
    type Value = f64;

    fn supports_density_differences(&self) -> bool {
        self.is_direct()
    }
    fn build_g(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        let [g] = checked(ctx, self, &[density], || {
            Ok([Self::build_g(self, ctx, density)?])
        })?;
        Ok(g)
    }
    fn build_j(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        let [j] = checked(ctx, self, &[density], || {
            Ok([Self::build_j(self, ctx, density)?])
        })?;
        Ok(j)
    }
    fn build_jk(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
        let [j, k] = checked(ctx, self, &[density], || {
            let (j, k) = Self::build_jk(self, ctx, density)?;
            Ok([j, k])
        })?;
        Ok((j, k))
    }
    fn build_jk_pair(
        &self,
        ctx: &Ctx,
        alpha: &Matrix<f64>,
        beta: &Matrix<f64>,
    ) -> Result<SpinPair<f64>> {
        let [ja, ka, jb, kb] = checked(ctx, self, &[alpha, beta], || {
            let (ja, ka, jb, kb) = Self::build_jk_pair(self, ctx, alpha, beta)?;
            Ok([ja, ka, jb, kb])
        })?;
        Ok((ja, ka, jb, kb))
    }
    fn build_g_from_orbitals(
        &self,
        ctx: &Ctx,
        density: &Matrix<f64>,
        orbitals: Orbitals<'_>,
    ) -> Result<Matrix<f64>> {
        validate_orbitals(ctx, density, orbitals)?;
        let [g] = checked(ctx, self, &[density], || {
            Ok([Self::build_g_from_orbitals(self, ctx, density, orbitals)?])
        })?;
        Ok(g)
    }
    fn build_jk_from_orbitals(
        &self,
        ctx: &Ctx,
        density: &Matrix<f64>,
        orbitals: Orbitals<'_>,
    ) -> Result<(Matrix<f64>, Matrix<f64>)> {
        validate_orbitals(ctx, density, orbitals)?;
        let [j, k] = checked(ctx, self, &[density], || {
            let (j, k) = Self::build_jk_from_orbitals(self, ctx, density, orbitals)?;
            Ok([j, k])
        })?;
        Ok((j, k))
    }
    fn build_jk_pair_from_orbitals(
        &self,
        ctx: &Ctx,
        alpha: &Matrix<f64>,
        beta: &Matrix<f64>,
        a: Orbitals<'_>,
        b: Orbitals<'_>,
    ) -> Result<SpinPair<f64>> {
        validate_orbitals(ctx, alpha, a)?;
        validate_orbitals(ctx, beta, b)?;
        let [ja, ka, jb, kb] = checked(ctx, self, &[alpha, beta], || {
            let (ja, ka, jb, kb) = Self::build_jk_pair_from_orbitals(self, ctx, alpha, beta, a, b)?;
            Ok([ja, ka, jb, kb])
        })?;
        Ok((ja, ka, jb, kb))
    }
    fn build_exchange_general(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        let [k] = checked(ctx, self, &[density], || {
            Ok([Self::build_exchange_general(self, ctx, density)?])
        })?;
        Ok(k)
    }
    fn build_exchange_antisymmetric(
        &self,
        ctx: &Ctx,
        density: &Matrix<f64>,
    ) -> Result<Matrix<f64>> {
        let [k] = checked(ctx, self, &[density], || {
            Ok([Self::build_exchange_antisymmetric(self, ctx, density)?])
        })?;
        Ok(k)
    }
    /// Formed from the exact integrals held, dense or packed
    /// (`repulsion/response.rs`), or from the fitted factors
    /// (`repulsion/response_fitted.rs`); declined for direct storage, and
    /// when the blocks would outweigh what is held.
    fn response_blocks(
        &self,
        ctx: &Ctx,
        occupied: &Matrix<f64>,
        virtual_: &Matrix<f64>,
    ) -> Result<Option<ResponseBlocks<f64>>> {
        let source = match self {
            Repulsion::Dense(values) => {
                let n = values.len().isqrt().isqrt();
                if n.checked_pow(4) != Some(values.len()) {
                    return Err(invalid("dense interaction storage must have n^4 elements"));
                }
                super::response::Source::Dense { n, values }
            }
            Repulsion::Packed(packed) => super::response::Source::Packed(packed),
            Repulsion::Fitted(_) | Repulsion::FittedPacked(_) => {
                finite(ctx, occupied)?;
                finite(ctx, virtual_)?;
                let Some(factors) = self.factors() else {
                    return Ok(None);
                };
                return super::response_fitted::blocks(ctx, factors, occupied, virtual_);
            }
            Repulsion::Direct(_) => return Ok(None),
        };
        finite(ctx, occupied)?;
        finite(ctx, virtual_)?;
        super::response::blocks(ctx, source, occupied, virtual_)
    }
}

// Admission of simultaneous returned matrices, not a bound on all provider
// scratch. Native builders retain their own scratch policy. No reservation is
// handed out for caller-owned returned matrices, matching OneBody::matrix.
pub(super) fn checked<const N: usize>(
    ctx: &Ctx,
    repulsion: &Repulsion,
    densities: &[&Matrix<f64>],
    build: impl FnOnce() -> Result<[Matrix<f64>; N]>,
) -> Result<[Matrix<f64>; N]> {
    ctx.check_cancelled()?;
    let n = match repulsion {
        Repulsion::Dense(values) => {
            let n = values.len().isqrt().isqrt();
            if n.checked_pow(4) != Some(values.len()) {
                return Err(invalid("dense interaction storage must have n^4 elements"));
            }
            n
        }
        Repulsion::Packed(packed) => packed.n(),
        Repulsion::Fitted(f) => {
            if f.nbf.checked_mul(f.nbf).and_then(|n| n.checked_mul(f.naux)) != Some(f.b.len()) {
                return Err(invalid("fitted interaction storage has the wrong shape"));
            }
            f.nbf
        }
        Repulsion::FittedPacked(f) => {
            if crate::df::pair_count(f.nbf).checked_mul(f.naux) != Some(f.b.len()) {
                return Err(invalid("fitted interaction storage has the wrong shape"));
            }
            f.nbf
        }
        Repulsion::Direct(d) => d.nbf(),
    };
    let bytes = matrix_bytes::<f64>(n)?
        .checked_mul(N as u64)
        .ok_or_else(|| invalid("contraction output size overflow"))?;
    for density in densities {
        if density.rows() != n || density.cols() != n {
            return Err(invalid(
                "density must match the interaction's square basis dimension",
            ));
        }
        finite(ctx, density)?;
    }
    ctx.memory().check(bytes)?;
    let output = build()?;
    for matrix in &output {
        if matrix.rows() != n || matrix.cols() != n {
            return Err(invalid("provider returned the wrong contraction shape"));
        }
        finite(ctx, matrix)?;
    }
    ctx.check_cancelled()?;
    Ok(output)
}

fn validate_orbitals(ctx: &Ctx, density: &Matrix<f64>, orbitals: Orbitals<'_>) -> Result<()> {
    ctx.check_cancelled()?;
    if orbitals.coefficients.rows() != density.rows()
        || orbitals.occupied > orbitals.coefficients.cols()
        || !orbitals.scale.is_finite()
        || orbitals.scale < 0.
    {
        return Err(invalid("invalid occupied-orbital factorization hint"));
    }
    finite(ctx, orbitals.coefficients)
}

fn finite(ctx: &Ctx, matrix: &Matrix<f64>) -> Result<()> {
    for chunk in matrix.as_slice().chunks(256) {
        ctx.check_cancelled()?;
        if chunk.iter().any(|v| !v.is_finite()) {
            return Err(QError::Numeric {
                operation: "two-electron contraction".into(),
                message: "nonfinite contraction input or output".into(),
            });
        }
    }
    Ok(())
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "basis.two_electron".into(),
        message: message.into(),
    }
}
