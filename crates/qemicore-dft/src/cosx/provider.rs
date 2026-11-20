//! `J` from one provider, `K` from the grid: the composition the SCF drivers
//! consume as a single two-electron interaction.
//!
//! With a density-fitted Coulomb provider this is the RIJCOSX combination;
//! with a direct or dense one it is exact `J` beside seminumerical `K`. The
//! Coulomb provider is only ever asked for `J` — its exchange, if it has one,
//! is never built — and every exchange-like contraction the drivers know
//! (symmetric, paired, general, antisymmetric) goes to the grid.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_scf::provider::{Capabilities, Exchange, Interaction};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::mean_field::{SpinPair, TwoElectron};

use super::{Cosx, Symmetry};

/// A two-electron interaction whose Coulomb part is `coulomb`'s and whose
/// exchange part is seminumerical.
#[derive(Clone, Copy)]
pub struct Composite<'a> {
    coulomb: &'a dyn TwoElectron<Value = f64>,
    exchange: &'a Cosx,
}

impl std::fmt::Debug for Composite<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Composite")
            .field("exchange", &self.exchange.points())
            .field("nbf", &self.exchange.nbf())
            .finish_non_exhaustive()
    }
}

impl<'a> Composite<'a> {
    /// Compose a Coulomb provider with a seminumerical exchange on the same
    /// ordered basis. That the two share a basis is the caller's statement:
    /// a provider behind a trait object cannot be asked.
    #[must_use]
    pub fn new(coulomb: &'a dyn TwoElectron<Value = f64>, exchange: &'a Cosx) -> Self {
        Self { coulomb, exchange }
    }

    /// The seminumerical exchange in use.
    #[must_use]
    pub fn exchange(&self) -> &Cosx {
        self.exchange
    }
}

impl<'a> Composite<'a> {
    /// What this composition is, for a result to record: the exchange grid,
    /// the fitting, the kernel's screening, and the caller's name for the
    /// Coulomb provider, which cannot be asked for one.
    ///
    /// A grid handed to [`Cosx::from_grid`] is identified by its point count
    /// alone; a caller with two such grids of one size tells them apart in
    /// `coulomb`.
    #[must_use]
    pub fn identity(&self, coulomb: &str) -> String {
        let grid = self.exchange.level().map_or_else(
            || "a caller's grid".to_owned(),
            |level| format!("grid level {}", level.number()),
        );
        format!(
            "seminumerical exchange ({grid}, {} points, fitting {:?}, pair screening {:?}) \
             beside Coulomb from {coulomb}",
            self.exchange.points(),
            self.exchange.fitting(),
            self.exchange.kernel.screening(),
        )
    }

    /// This composition as the molecular drivers take it
    /// ([`qemicore_scf::provider`]), under `identity`.
    ///
    /// What is stated for it, and why each statement holds:
    ///
    /// * the exchange is **bare** — `K(P)` of the seminumerical tensor with
    ///   no fraction in it, so a hybrid's fraction is the driver's to apply;
    /// * **response** — the general exchange is the same tensor contracted
    ///   with a density of any symmetry (`K(P)ᵀ = K(Pᵀ)`), so Newton steps
    ///   and the stability analysis differentiate the energy the Fock builds
    ///   minimise. That the Coulomb provider is a fixed linear map too is
    ///   the statement [`Self::new`]'s caller makes about it;
    /// * **no native kernel** — the seminumerical tensor is not the Coulomb
    ///   integrals, and the native derivative integrals are not its
    ///   derivative: analytic gradients, Hessians and response are refused
    ///   on a state converged here.
    ///
    /// # Errors
    /// Refuses a workspace size the address space cannot hold.
    pub fn interaction(&'a self, identity: &'a str) -> Result<Interaction<'a>> {
        Ok(Interaction {
            provider: self,
            identity,
            capabilities: Capabilities {
                exchange: Exchange::Bare,
                response: true,
                native_kernel: false,
            },
            workspace_bytes: self.exchange.provider_workspace_bytes()?,
        })
    }
}

impl TwoElectron for Composite<'_> {
    type Value = f64;

    /// The exchange is a fixed linear map of the density up to the kernel's
    /// declared screening, so history is as reusable as the Coulomb
    /// provider's own.
    fn supports_density_differences(&self) -> bool {
        self.coulomb.supports_density_differences()
    }

    fn build_g(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        let (j, k) = self.build_jk(ctx, density)?;
        j.axpy(-0.5, &k)
    }

    fn build_j(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.coulomb.build_j(ctx, density)
    }

    fn build_jk(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
        let k = self.exchange.exchange(ctx, density)?;
        Ok((self.coulomb.build_j(ctx, density)?, k))
    }

    fn build_jk_pair(
        &self,
        ctx: &Ctx,
        alpha: &Matrix<f64>,
        beta: &Matrix<f64>,
    ) -> Result<SpinPair<f64>> {
        let mut built = self
            .exchange
            .build(ctx, &[alpha, beta], Symmetry::Symmetric)?
            .exchange
            .into_iter();
        let (Some(ka), Some(kb)) = (built.next(), built.next()) else {
            return Err(qemicore_common::QError::Internal {
                location: "cosx::provider".into(),
                message: "a paired build returned fewer than two matrices".into(),
            });
        };
        Ok((
            self.coulomb.build_j(ctx, alpha)?,
            ka,
            self.coulomb.build_j(ctx, beta)?,
            kb,
        ))
    }

    fn build_exchange_general(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.exchange.exchange_general(ctx, density)
    }
}
