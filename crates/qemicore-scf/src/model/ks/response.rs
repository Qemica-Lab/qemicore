//! Retained contributed valence KS nuclear response on one finest model mesh.
//! The owned contribution supplies SCF values, explicit nuclear derivatives and
//! the density kernel. No callback substitution, displaced SCF or HF fallback.
use super::{KohnSham, Spin};
use crate::{cpks, fock::FockResponse};
use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::{
    Repulsion, autodiff,
    relativistic::semilocal::{Site, analytic},
};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

mod build;
mod directional;
pub mod hessian;
mod plan;
pub use super::gradient::Settings;
pub use plan::{WorkPlan, work_plan};

/// Additional retained matrices/provider beyond the native KS state allowance.
pub const REFERENCE_BYTES: u64 = 8 << 20;
/// Retained radial/callback reports, physical multiplier and bounded scratch.
pub const RESPONSE_BYTES: u64 = 2 << 20;

/// Fixed-AO-density contribution derivative, excluding hybrid J/K and Pulay.
#[derive(Debug)]
pub struct NuclearTerms {
    /// Full explicit contribution energy derivative in the supplied direction.
    pub energy_derivative: f64,
    /// Explicit potential derivatives, alpha then beta, one-spin convention.
    pub fock: [Matrix<f64>; 2],
}

/// One immutable contribution for SCF, density response and nuclear response.
/// Implementations retain their actual basis/grid/parameters. Display names do
/// not prove identity or variational consistency. Persistent contribution storage
/// is separately caller-funded; nuclear scratch uses the supplied isolated quota.
pub trait NuclearContribution: FockResponse {
    /// Differentiate the contribution at fixed AO densities. `direction` has one
    /// dimensionless Cartesian triple per atom; unit seeds give per-Bohr changes.
    /// # Errors
    /// Propagates unsupported response, invalid data, memory and cancellation.
    fn nuclear_terms(
        &self,
        ctx: &Ctx,
        density: [&Matrix<f64>; 2],
        direction: &[[f64; 3]],
    ) -> Result<NuclearTerms>;
}

/// One owned contribution and full-rank native valence KS reference.
/// Interior-mutability changes to a supplied contribution violate its contract;
/// metadata/value checks cannot prove arbitrary user callback consistency.
#[derive(Debug)]
pub struct Reference<'a, C> {
    ctx: &'a Ctx,
    mol: &'a Molecule,
    basis: &'a BasisSet,
    sites: &'a [Site<'a>],
    settings: Settings,
    plan: WorkPlan,
    contribution: C,
    state: KohnSham<'a>,
    overlap: Matrix<f64>,
    core: Matrix<f64>,
    fock: [Matrix<f64>; 2],
    weighted: Matrix<f64>,
    eri: Repulsion,
    _memory: Reservation<'a>,
}

/// A relaxed direction, with output arrays and raw radial evidence funded.
#[derive(Debug)]
pub struct Response<'a> {
    /// Integral-only model values and fixed-density tangents.
    pub explicit: autodiff::response::model::Terms<'a, 2>,
    /// Actual contribution's explicit energy and spin-potential tangents.
    pub contribution: NuclearTerms,
    /// Complete fixed-density Fock tangents, including the contribution.
    pub fock_explicit: [Matrix<f64>; 2],
    /// Coupled moving-metric KS density/frame/physical Fock response.
    pub relaxed: cpks::directional::Response<'a>,
    /// Derivative of W=sum_s P_s F_s P_s, not orbital-energy labels.
    pub weighted_density: Matrix<f64>,
    /// Full stationary directional energy derivative, Ha/Bohr.
    pub energy_derivative: f64,
    /// Absolute reconstructed reference energy discrepancy, Ha.
    pub energy_consistency_change: f64,
    /// Complete independently accepted net/raw radial comparisons.
    pub refinement: Vec<analytic::Refinement>,
    _memory: Reservation<'a>,
}

impl<C> Reference<'_, C> {
    /// Actual immutable valence KS state.
    #[must_use]
    pub fn state(&self) -> &KohnSham<'_> {
        &self.state
    }
    /// Actual retained contribution; never rebuilt from a display name.
    #[must_use]
    pub fn contribution(&self) -> &C {
        &self.contribution
    }
    /// Preconstruction and live-direction admission.
    #[must_use]
    pub fn work_plan(&self) -> WorkPlan {
        self.plan
    }
    /// Physical, unshifted spin Focks.
    #[must_use]
    pub fn fock(&self) -> [&Matrix<f64>; 2] {
        self.fock.each_ref()
    }
    /// Common AO metric.
    #[must_use]
    pub fn overlap(&self) -> &Matrix<f64> {
        &self.overlap
    }
    /// Physical total Pulay multiplier.
    #[must_use]
    pub fn weighted_density(&self) -> &Matrix<f64> {
        &self.weighted
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "scf.model.ks.response".into(),
        message: message.into(),
    }
}

fn consistent(a: &Matrix<f64>, b: &Matrix<f64>) -> Result<()> {
    if a.rows() != b.rows()
        || a.cols() != b.cols()
        || !a.all_finite()
        || !b.all_finite()
        || a.axpy(-1., b)?.max_abs() > 2e-9 * a.max_abs().max(1.)
    {
        return Err(invalid(
            "explicit values differ from the retained KS reference",
        ));
    }
    Ok(())
}
