//! `J` from a fitted Coulomb build, `K` from the grid: RI-J + COSX as one
//! two-electron interaction.
//!
//! A hybrid functional's Fock matrix needs a Coulomb matrix and an exchange
//! matrix, and the cheapest good approximation to each is a different one:
//! the density-fitted Coulomb build for `J`, the seminumerical build for
//! `K`. [`JK`] puts the two behind the single
//! [`qemicore_tensor::mean_field::TwoElectron`] contract the SCF drivers
//! consume, so the pair is one route with one identity.
//!
//! The Coulomb half is named, not inferred ([`Coulomb`]): the stored
//! three-index tensor, the split build that never stores it
//! ([`crate::rij::split::SplitRij`]), or any other provider's `J` (an exact
//! one makes the exchange grid the only approximation, which is how the grid
//! error is measured). Only `J` is ever asked of the Coulomb half; every
//! exchange-like contraction goes to the grid.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::mean_field::{SpinPair, TwoElectron};

use super::exchange::{Exchange, Symmetry};
use crate::repulsion::Repulsion;
use crate::rij::split::{self, SplitRij};

/// Where the Coulomb matrix comes from.
#[derive(Clone, Copy)]
pub enum Coulomb<'a> {
    /// The stored fitted tensor: a [`Repulsion`] that is density-fitted, in
    /// either storage. Its exchange is never built.
    Stored(&'a Repulsion),
    /// The fitted Coulomb matrix without the stored tensor.
    Split(&'a SplitRij),
    /// Another provider's Coulomb build, on the same ordered basis. An exact
    /// provider here gives exact `J` beside seminumerical `K`.
    Provider(&'a dyn TwoElectron<Value = f64>),
}

impl std::fmt::Debug for Coulomb<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl Coulomb<'_> {
    /// The build, in words, for an identity.
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            Self::Stored(_) => "RI-J from the stored fitted tensor",
            Self::Split(_) => "split RI-J",
            Self::Provider(_) => "the Coulomb build of a supplied provider",
        }
    }

    fn build(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        match self {
            Self::Stored(repulsion) => TwoElectron::build_j(*repulsion, ctx, density),
            Self::Split(handle) => handle.coulomb(ctx, density),
            Self::Provider(provider) => provider.build_j(ctx, density),
        }
    }
}

/// A two-electron interaction whose Coulomb part is a named build and whose
/// exchange part is seminumerical.
#[derive(Debug, Clone, Copy)]
pub struct JK<'a> {
    coulomb: Coulomb<'a>,
    exchange: &'a Exchange,
}

impl<'a> JK<'a> {
    /// Compose a Coulomb build with a seminumerical exchange on the same
    /// ordered basis.
    ///
    /// # Errors
    /// Refuses a [`Coulomb::Stored`] handle that is not density-fitted, and
    /// a split handle whose basis has another size than the exchange's. That
    /// a [`Coulomb::Provider`] or a stored tensor shares the basis is the
    /// caller's statement: neither can be asked.
    pub fn new(coulomb: Coulomb<'a>, exchange: &'a Exchange) -> Result<Self> {
        match coulomb {
            Coulomb::Stored(repulsion) if !repulsion.is_fitted() => {
                return Err(QError::InvalidInput {
                    field: "integrals.seminumerical_exchange.coulomb".into(),
                    message: "Coulomb::Stored takes the density-fitted tensor; hand an exact \
                              provider over as Coulomb::Provider, so the route's identity says \
                              which Coulomb matrix it built"
                        .into(),
                });
            }
            Coulomb::Split(handle) if handle.nbf() != exchange.nbf() => {
                return Err(QError::InvalidInput {
                    field: "integrals.seminumerical_exchange.coulomb".into(),
                    message: format!(
                        "the split Coulomb build is over {} functions and the exchange over {}",
                        handle.nbf(),
                        exchange.nbf()
                    ),
                });
            }
            _ => {}
        }
        Ok(Self { coulomb, exchange })
    }

    /// The seminumerical exchange in use.
    #[must_use]
    pub fn exchange(&self) -> &'a Exchange {
        self.exchange
    }

    /// The Coulomb build in use.
    #[must_use]
    pub fn coulomb(&self) -> Coulomb<'a> {
        self.coulomb
    }

    /// The same Coulomb build beside another exchange: how a grid schedule
    /// evaluates one density on two quadratures.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn with_exchange(&self, exchange: &'a Exchange) -> Result<Self> {
        Self::new(self.coulomb, exchange)
    }

    /// What this composition is, for a result to record. `coulomb` says what
    /// the Coulomb half cannot say of itself: the auxiliary set of a fit
    /// (`"def2-universal-JKFIT"`), or the provider's own description.
    #[must_use]
    pub fn identity(&self, coulomb: &str) -> String {
        format!(
            "{} beside {} ({coulomb})",
            self.exchange.identity(),
            self.coulomb.name()
        )
    }

    /// The largest transient storage one contraction needs: the exchange
    /// build's, plus the split build's scratch where that is the Coulomb
    /// half. A stored tensor or a supplied provider admits its own.
    ///
    /// # Errors
    /// Refuses a size the address space cannot hold.
    pub fn workspace_bytes(&self) -> Result<u64> {
        let exchange = self.exchange.provider_workspace_bytes()?;
        let coulomb = match self.coulomb {
            Coulomb::Split(handle) => {
                split::coulomb_scratch_bytes(handle.nbf(), handle.naux_offered())
            }
            Coulomb::Stored(_) | Coulomb::Provider(_) => 0,
        };
        exchange
            .checked_add(coulomb)
            .ok_or_else(|| QError::InvalidInput {
                field: "integrals.seminumerical_exchange.workspace".into(),
                message: "route workspace size overflow".into(),
            })
    }
}

impl TwoElectron for JK<'_> {
    type Value = f64;

    /// The exchange is a fixed linear map of the density up to the kernel's
    /// declared screening, so history is as reusable as the Coulomb half's
    /// own. The split build is a fixed linear map too, but answers as the
    /// stored tensor does, so the two iterate alike.
    fn supports_density_differences(&self) -> bool {
        match self.coulomb {
            Coulomb::Stored(repulsion) => repulsion.supports_density_differences(),
            Coulomb::Split(_) => false,
            Coulomb::Provider(provider) => provider.supports_density_differences(),
        }
    }

    fn build_g(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        let (j, k) = self.build_jk(ctx, density)?;
        j.axpy(-0.5, &k)
    }

    fn build_j(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.coulomb.build(ctx, density)
    }

    fn build_jk(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
        let k = self.exchange.exchange(ctx, density)?;
        Ok((self.coulomb.build(ctx, density)?, k))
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
            return Err(QError::Internal {
                location: "seminumerical_k::route".into(),
                message: "a paired build returned fewer than two matrices".into(),
            });
        };
        Ok((
            self.coulomb.build(ctx, alpha)?,
            ka,
            self.coulomb.build(ctx, beta)?,
            kb,
        ))
    }

    fn build_exchange_general(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.exchange.exchange_general(ctx, density)
    }
}
