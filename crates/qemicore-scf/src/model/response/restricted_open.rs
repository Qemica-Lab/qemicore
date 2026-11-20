//! Native shared-orbital valence response; never an independent-spin substitute.
use super::{consistent, invalid};
use crate::cphf::directional::restricted_open as coupled;
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::{
    Repulsion, autodiff,
    relativistic::semilocal::{Site, analytic},
};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

pub use super::{BUILD_SCRATCH_BYTES, REFERENCE_BYTES, RESPONSE_BYTES, Settings, WorkPlan};
mod build;
mod directional;
pub mod hessian;

/// Price the same two-spin matrices with one shared frame, before SCF.
/// No radial quadrature, rank certificate or response solve. Caller inputs are
/// additional; quotes are independent of the effective-Fock convention.
///
/// # Errors
/// Inherits native model/domain/control, positive occupation, memory and
/// cancellation checks. Requires positive alpha>=beta fitting the AO dimension.
pub fn work_plan(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
) -> Result<WorkPlan> {
    super::work_plan(ctx, mol, basis, sites, settings)
}

/// One actual full-rank stationary model ROHF state and its immutable operators.
/// Physical atoms remain unchanged. No stability, lowest-root or accuracy claim.
#[derive(Debug)]
pub struct Reference<'a> {
    ctx: &'a Ctx,
    mol: &'a Molecule,
    basis: &'a BasisSet,
    sites: &'a [Site<'a>],
    settings: Settings,
    plan: WorkPlan,
    state: crate::model::Rohf<'a>,
    overlap: Matrix<f64>,
    core: Matrix<f64>,
    fock: [Matrix<f64>; 2],
    weighted: Matrix<f64>,
    eri: Repulsion,
    _memory: Reservation<'a>,
}

/// One nuclear response with shared-frame transport and full physical Pulay terms.
#[derive(Debug)]
pub struct Response<'a> {
    /// Supplied-model overlap/core and fixed-density physical spin-Fock tangents.
    pub explicit: autodiff::response::model::Terms<'a, 2>,
    /// Relaxed shared frame, spin densities and transported physical Focks.
    pub relaxed: coupled::Response<'a>,
    /// Full derivative of C sym(sum_s F_s,MO n_s) C^T, including shared-frame terms.
    pub weighted_density: Matrix<f64>,
    /// Stationary model energy derivative including effective ions and Pulay.
    pub energy_derivative: f64,
    /// Absolute same-Hamiltonian energy reconstruction discrepancy, Ha.
    pub energy_consistency_change: f64,
    /// Complete independent value/first net and raw-term radial comparisons.
    pub refinement: Vec<analytic::Refinement>,
    _memory: Reservation<'a>,
}

impl Reference<'_> {
    /// Actual typed ROHF result, including convention and fixed SCF controls.
    #[must_use]
    pub fn state(&self) -> &crate::model::Rohf<'_> {
        &self.state
    }
    /// Fixed radial envelope and first-order controls.
    #[must_use]
    pub fn settings(&self) -> Settings {
        self.settings
    }
    /// Complete reference and directional admission quotes.
    #[must_use]
    pub fn work_plan(&self) -> WorkPlan {
        self.plan
    }
    /// Common AO metric.
    #[must_use]
    pub fn overlap(&self) -> &Matrix<f64> {
        &self.overlap
    }
    /// Physical alpha/beta Focks, not the effective ROHF Fock.
    #[must_use]
    pub fn fock(&self) -> [&Matrix<f64>; 2] {
        self.fock.each_ref()
    }
    /// Physical shared-orbital multiplier including closed/open cross terms.
    #[must_use]
    pub fn weighted_density(&self) -> &Matrix<f64> {
        &self.weighted
    }
    /// Same retained unscreened provider used by SCF and every response.
    #[must_use]
    pub fn repulsion(&self) -> &Repulsion {
        &self.eri
    }
}
