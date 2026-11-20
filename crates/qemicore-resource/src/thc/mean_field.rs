//! Identical shared mean-field arithmetic for fitted and explicitly transported interactions.
use super::{Factorization, finite, invalid, numeric, reserve, size, transport::Transformed};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{
    dense::Matrix,
    mean_field::{SpinPair, TwoElectron},
};

// Both providers expose the same immutable leaves/core and native contraction.
// Keep validation, admission and arithmetic in one implementation. A transported
// view is not a refit: no normalization, rank limit or product-metric test belongs here.
macro_rules! mean_field {
    ($provider:ty) => {
        impl $provider {
            /// Conservative workspace for any shared mean-field contraction, rounded
            /// to a MiB class. Includes four simultaneously returned matrices and the
            /// existing contraction scratch, but not retained source/view storage.
            /// Pass sufficient extra provider allowance to a finite-basis consumer;
            /// its default eight-matrix region need not fit a large THC core.
            /// Outputs become caller-owned/admission-only on return.
            ///
            /// # Errors
            /// Refuses checked-size overflow.
            pub fn mean_field_workspace_bytes(&self) -> Result<u64> {
                let n = self.leaves().rows();
                let scratch = size(n, self.leaves().cols(), 1, 0)?;
                let outputs = qemicore_tensor::operator::matrix_bytes::<f64>(n)?
                    .checked_mul(4)
                    .ok_or_else(numeric)?;
                scratch
                    .checked_add(outputs)
                    .and_then(|v| v.checked_add((1 << 20) - 1))
                    .map(|v| (v >> 20) << 20)
                    .filter(|&v| isize::try_from(v).is_ok())
                    .ok_or_else(numeric)
            }

            fn shared<T>(
                &self,
                ctx: &Ctx,
                densities: &[&Matrix<f64>],
                symmetric: bool,
                build: impl FnOnce(&Ctx) -> Result<T>,
            ) -> Result<T> {
                ctx.check_cancelled()?;
                for p in densities {
                    if p.rows() != self.leaves().rows() || p.cols() != p.rows() || !p.all_finite() {
                        return Err(invalid("density must be finite and match the THC basis"));
                    }
                    if symmetric {
                        let scale = p.max_abs().max(1.0);
                        for i in 0..p.rows() {
                            ctx.check_cancelled()?;
                            for j in 0..i {
                                if (p.get(i, j) / scale - p.get(j, i) / scale).abs() > 1e-12 {
                                    return Err(invalid(
                                        "shared J/K/G requires a symmetric density",
                                    ));
                                }
                            }
                        }
                    }
                }
                let bytes = self.mean_field_workspace_bytes()?;
                let _memory = reserve(ctx, bytes)?;
                // The parent pays for scratch plus every retained output once. Existing
                // contraction admission operates inside that already charged region.
                let work = ctx.child("thc/mean-field").with_memory_limit(size(
                    self.leaves().rows(),
                    self.leaves().cols(),
                    1,
                    0,
                )?);
                build(&work)
            }
        }

        impl TwoElectron for $provider {
            type Value = f64;

            fn supports_density_differences(&self) -> bool {
                true
            }

            fn build_g(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
                self.shared(ctx, &[p], true, |work| {
                    let (j, k) = self.contract(work, p)?;
                    let g = j.axpy(-0.5, &k)?;
                    finite(&g)?;
                    Ok(g)
                })
            }

            fn build_j(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
                self.shared(ctx, &[p], true, |work| {
                    self.contract(work, p).map(|(j, _)| j)
                })
            }

            fn build_jk(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
                self.shared(ctx, &[p], true, |work| self.contract(work, p))
            }

            fn build_jk_pair(
                &self,
                ctx: &Ctx,
                a: &Matrix<f64>,
                b: &Matrix<f64>,
            ) -> Result<SpinPair<f64>> {
                self.shared(ctx, &[a, b], true, |work| {
                    let (ja, ka) = self.contract(work, a)?;
                    let (jb, kb) = self.contract(work, b)?;
                    Ok((ja, ka, jb, kb))
                })
            }

            fn build_exchange_general(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
                self.shared(ctx, &[p], false, |work| {
                    self.contract(work, p).map(|(_, k)| k)
                })
            }
        }
    };
}

mean_field!(Factorization<'_>);
mean_field!(Transformed<'_, '_>);
