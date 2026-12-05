//! Fixed-reference density derivatives of native integral representations.
use super::{Repulsion, mean_field::checked};
use crate::two_electron::require_symmetric;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{
    dense::Matrix,
    mean_field::{SpinPair, TwoElectron},
};

/// Borrowed linear density map at a declared reference screening scale.
///
/// Dense arithmetic is unchanged. Fitted exchange contracts the retained
/// factors directly, without trial-density eigentruncation or an absolute
/// eigensolver stopping threshold. Direct shell-quartet decisions use
/// the largest absolute entry across the supplied reference densities, never
/// the magnitude of a response vector. This is the piecewise derivative of a
/// fresh direct build away from screening boundaries, not a derivative through
/// threshold crossings or incremental-build history. Basis/Schwarz motion is
/// not included. A retained reference Fock and explicit derivatives must use
/// the same convention; the wrapper does not certify that correspondence.
/// No integral/basis data is copied and no four-index tensor is allocated.
#[derive(Debug, Clone, Copy)]
pub struct Linearized<'a> {
    repulsion: &'a Repulsion,
    density_scale: f64,
}

impl Repulsion {
    /// Freeze density-dependent screening for response contractions.
    ///
    /// Supply the density used by the fresh reference build: one total density
    /// for restricted J/K, or both one-spin densities for a paired unrestricted
    /// build. All subsequent channels share those screening decisions, including
    /// signed, zero and arbitrarily small response directions. Dense/fitted
    /// integrals are borrowed unchanged; fitted response exchange uses the full
    /// factor contraction rather than the SCF density-rank optimization.
    /// Caller-owned references and provider
    /// scratch remain additional to the normal contraction output admission.
    ///
    /// # Errors
    /// Refuses an empty list, malformed/nonfinite/asymmetric densities or an
    /// invalid direct threshold; propagates cancellation and resource failures.
    pub fn linearized<'a>(
        &'a self,
        ctx: &Ctx,
        reference_densities: &[&Matrix<f64>],
    ) -> Result<Linearized<'a>> {
        ctx.check_cancelled()?;
        if reference_densities.is_empty() {
            return Err(invalid("at least one reference density is required"));
        }
        checked::<0>(ctx, self, reference_densities, || Ok([]))?;
        for density in reference_densities {
            require_symmetric(density, "linearized reference")?;
        }
        if let Self::Direct(direct) = self
            && (!direct.threshold().is_finite() || direct.threshold() < 0.0)
        {
            return Err(invalid("direct threshold must be finite and nonnegative"));
        }
        let density_scale = reference_densities
            .iter()
            .map(|d| d.max_abs())
            .fold(0.0_f64, f64::max)
            .max(f64::MIN_POSITIVE);
        ctx.check_cancelled()?;
        Ok(Linearized {
            repulsion: self,
            density_scale,
        })
    }
}

impl Linearized<'_> {
    /// Frozen direct screening factor; `None` for dense/fitted interactions.
    #[must_use]
    pub fn screening_density_scale(&self) -> Option<f64> {
        self.repulsion.is_direct().then_some(self.density_scale)
    }

    fn single(
        &self,
        ctx: &Ctx,
        density: &Matrix<f64>,
        coulomb: bool,
        exchange: bool,
    ) -> Result<(Matrix<f64>, Matrix<f64>)> {
        let [j, k] = checked(ctx, self.repulsion, &[density], || {
            let pair = match self.repulsion {
                Repulsion::Direct(direct) => direct
                    .response(ctx, &[density], self.density_scale, coulomb, exchange)?
                    .pop()
                    .ok_or_else(|| invalid("missing direct response"))?,
                Repulsion::Fitted(_) | Repulsion::FittedPacked(_) => {
                    let factors = self
                        .repulsion
                        .factors()
                        .ok_or_else(|| invalid("missing fitted factors"))?;
                    (
                        if coulomb {
                            factors.coulomb(ctx, density)?
                        } else {
                            Matrix::square(density.rows())
                        },
                        if exchange {
                            factors.exchange_general(ctx, density)?
                        } else {
                            Matrix::square(density.rows())
                        },
                    )
                }
                Repulsion::Dense(_) | Repulsion::Packed(_) if !coulomb => (
                    Matrix::square(density.rows()),
                    self.repulsion.build_exchange_general(ctx, density)?,
                ),
                Repulsion::Dense(_) | Repulsion::Packed(_) if !exchange => (
                    self.repulsion.build_j(ctx, density)?,
                    Matrix::square(density.rows()),
                ),
                Repulsion::Dense(_) | Repulsion::Packed(_) => {
                    self.repulsion.build_jk(ctx, density)?
                }
            };
            Ok([pair.0, pair.1])
        })?;
        Ok((j, k))
    }
}

impl TwoElectron for Linearized<'_> {
    type Value = f64;

    fn supports_density_differences(&self) -> bool {
        true
    }

    fn build_g(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        if matches!(self.repulsion, Repulsion::Dense(_) | Repulsion::Packed(_)) {
            return TwoElectron::build_g(self.repulsion, ctx, density);
        }
        let (j, k) = self.build_jk(ctx, density)?;
        j.axpy(-0.5, &k)
    }

    fn build_j(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        require_symmetric(density, "linearized J")?;
        Ok(self.single(ctx, density, true, false)?.0)
    }

    fn build_jk(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
        require_symmetric(density, "linearized J/K")?;
        self.single(ctx, density, true, true)
    }

    fn build_jk_pair(
        &self,
        ctx: &Ctx,
        alpha: &Matrix<f64>,
        beta: &Matrix<f64>,
    ) -> Result<SpinPair<f64>> {
        require_symmetric(alpha, "linearized J/K alpha")?;
        require_symmetric(beta, "linearized J/K beta")?;
        let [ja, ka, jb, kb] = checked(ctx, self.repulsion, &[alpha, beta], || {
            if let Repulsion::Direct(direct) = self.repulsion {
                let mut out =
                    direct.response(ctx, &[alpha, beta], self.density_scale, true, true)?;
                let (jb, kb) = out.pop().ok_or_else(|| invalid("missing beta response"))?;
                let (ja, ka) = out.pop().ok_or_else(|| invalid("missing alpha response"))?;
                Ok([ja, ka, jb, kb])
            } else if self.repulsion.is_fitted() {
                let (ja, ka) = self.single(ctx, alpha, true, true)?;
                let (jb, kb) = self.single(ctx, beta, true, true)?;
                Ok([ja, ka, jb, kb])
            } else {
                let (ja, ka, jb, kb) = self.repulsion.build_jk_pair(ctx, alpha, beta)?;
                Ok([ja, ka, jb, kb])
            }
        })?;
        Ok((ja, ka, jb, kb))
    }

    fn build_exchange_general(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        Ok(self.single(ctx, density, false, true)?.1)
    }

    /// The integral-direct interaction digests every density of a pass
    /// against the quartets it evaluates once, so a batch of trial densities
    /// costs one evaluation of the integrals and one digestion each. The
    /// screening is the reference's, fixed, and each density has accumulators
    /// of its own: what a density gets does not depend on its companions,
    /// and the batch is cut into passes by the memory at hand without the
    /// cut showing in a number. The stored and fitted interactions have no
    /// traversal to share and decline.
    fn build_general_many(
        &self,
        ctx: &Ctx,
        densities: &[&Matrix<f64>],
        coulomb: bool,
        exchange: bool,
    ) -> Result<Option<Vec<(Matrix<f64>, Matrix<f64>)>>> {
        let Repulsion::Direct(direct) = self.repulsion else {
            return Ok(None);
        };
        checked::<0>(ctx, self.repulsion, densities, || Ok([]))?;
        let mut out = Vec::with_capacity(densities.len());
        let mut rest = densities;
        while !rest.is_empty() {
            // The largest pass the budget holds, one density at the least:
            // a single density is the build every other contraction makes
            // and is refused, if it is, where that one would be.
            let most = rest.len().min(RESPONSE_BATCH);
            let take = (2..=most)
                .rev()
                .find(|&k| ctx.memory().check(direct.build_bytes(k)).is_ok())
                .unwrap_or(1);
            let (pass, later) = rest.split_at(take);
            out.extend(direct.response(ctx, pass, self.density_scale, coulomb, exchange)?);
            rest = later;
        }
        if out.iter().any(|(j, k)| !j.all_finite() || !k.all_finite()) {
            return Err(invalid("direct response returned a nonfinite contraction"));
        }
        ctx.check_cancelled()?;
        Ok(Some(out))
    }
}

/// Most trial densities one integral-direct response pass digests. A pass
/// costs one evaluation of the integrals whatever it digests, so the saving
/// of a larger pass falls as one over its size while the accumulators it
/// holds grow with it; at eight the evaluation is an eighth of a density's
/// share.
const RESPONSE_BATCH: usize = 8;

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "basis.two_electron.linearized".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
