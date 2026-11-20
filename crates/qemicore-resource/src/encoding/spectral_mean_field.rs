//! Shared real mean-field callbacks over the retained spectral interaction.
use super::{
    DoubleFactorized, spectral_invalid, spectral_numeric, spectral_transport::Transformed,
};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{
    dense::Matrix,
    mean_field::{SpinPair, TwoElectron},
    workspace::Reservation,
};

macro_rules! mean_field {
    ($provider:ty) => {
        impl $provider {
            /// Conservative workspace for every shared mean-field callback, rounded
            /// to a MiB class. Covers simultaneous paired outputs and rank-aware
            /// kernel scratch, including projected columns outnumbering target orbitals;
            /// 4096 bytes cover fixed metadata. Original factors retain eight matrices.
            /// Retained factor storage is additional. Returned matrices become caller-
            /// owned/admission-only; this does not retain their allocation charge.
            ///
            /// # Errors
            /// Refuses checked-size overflow.
            pub fn mean_field_workspace_bytes(&self) -> Result<u64> {
                qemicore_tensor::operator::matrix_bytes::<f64>(self.orbitals())?
                    .checked_mul(3)
                    .and_then(|v| v.checked_add(self.kernel_workspace_bytes().ok()?))
                    .and_then(|v| v.checked_add(4096))
                    .and_then(|v| v.checked_add((1 << 20) - 1))
                    .map(|v| (v >> 20) << 20)
                    .filter(|&v| isize::try_from(v).is_ok())
                    .ok_or_else(|| spectral_invalid("shared spectral workspace overflow"))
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
                    if p.rows() != self.orbitals() || p.cols() != p.rows() || !p.all_finite() {
                        return Err(spectral_invalid(
                            "finite density matching the spectral basis required",
                        ));
                    }
                    if symmetric {
                        let scale = p.max_abs().max(1.0);
                        for i in 0..p.rows() {
                            ctx.check_cancelled()?;
                            for j in 0..i {
                                if (p.get(i, j) / scale - p.get(j, i) / scale).abs() > 1e-12 {
                                    return Err(spectral_invalid(
                                        "shared J/K/G requires a symmetric density",
                                    ));
                                }
                            }
                        }
                    }
                }
                let _memory = Reservation::new(ctx, self.mean_field_workspace_bytes()?)?;
                let kernel = self.kernel_workspace_bytes()?;
                // The parent funds retained outputs plus scratch once. The existing
                // kernel's separate admission cannot spend the paired-output region.
                let work = ctx.child("spectral/mean-field").with_memory_limit(kernel);
                let result = build(&work)?;
                ctx.check_cancelled()?;
                Ok(result)
            }
        }

        impl TwoElectron for $provider {
            type Value = f64;

            fn supports_density_differences(&self) -> bool {
                true
            }

            fn build_g(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
                self.shared(ctx, &[p], true, |work| {
                    let (j, k) = self.coulomb_exchange(work, p)?;
                    let g = j.axpy(-0.5, &k)?;
                    if !g.all_finite() {
                        return Err(spectral_numeric(
                            "nonfinite shared restricted Fock contribution",
                        ));
                    }
                    Ok(g)
                })
            }

            fn build_j(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
                self.shared(ctx, &[p], true, |work| {
                    self.coulomb_exchange(work, p).map(|(j, _)| j)
                })
            }

            fn build_jk(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
                self.shared(ctx, &[p], true, |work| self.coulomb_exchange(work, p))
            }

            fn build_jk_pair(
                &self,
                ctx: &Ctx,
                a: &Matrix<f64>,
                b: &Matrix<f64>,
            ) -> Result<SpinPair<f64>> {
                self.shared(ctx, &[a, b], true, |work| {
                    let (ja, ka) = self.coulomb_exchange(work, a)?;
                    let (jb, kb) = self.coulomb_exchange(work, b)?;
                    Ok((ja, ka, jb, kb))
                })
            }

            fn build_exchange_general(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
                self.shared(ctx, &[p], false, |work| {
                    self.coulomb_exchange(work, p).map(|(_, k)| k)
                })
            }
        }
    };
}

mean_field!(DoubleFactorized<'_>);
mean_field!(Transformed<'_, '_>);
