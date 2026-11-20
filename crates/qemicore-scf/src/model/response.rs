//! Relaxed valence UHF nuclear response on one native finest-mesh reference.
//! No numerical electronic derivative, extra SCF per direction or public job.
use crate::cphf::directional::unrestricted as coupled;
use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::{
    Repulsion, autodiff,
    relativistic::semilocal::{Site, analytic},
};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

pub use super::extended::gradient::Settings;
mod build;
mod directional;
pub mod hessian;
mod plan;
pub mod restricted;
pub mod restricted_open;
pub use plan::{WorkPlan, work_plan};

/// Typed state, model reports, dense unscreened ERIs and bounded AO matrices.
pub const REFERENCE_BYTES: u64 = 16 << 20;
/// Minimum parent-funded construction quota, excluding the retained reference.
/// The actual plan also covers source-owned dense integral workspace quotes.
pub const BUILD_SCRATCH_BYTES: u64 = 16 << 20;
/// Retained radial reports, Pulay derivative and bounded directional driver work.
/// Explicit and coupled matrix owners add their separately quoted storage.
pub const RESPONSE_BYTES: u64 = 2 << 20;

/// One stationary valence UHF reference; physical atoms are never rewritten.
/// Model SCF converges on one fixed finest mesh and unscreened Hamiltonian.
/// This is not an ordinary all-electron result, a KS state or a stability proof.
#[derive(Debug)]
pub struct Reference<'a> {
    ctx: &'a Ctx,
    mol: &'a Molecule,
    basis: &'a BasisSet,
    sites: &'a [Site<'a>],
    settings: Settings,
    plan: WorkPlan,
    state: super::Uhf<'a>,
    overlap: Matrix<f64>,
    core: Matrix<f64>,
    fock: [Matrix<f64>; 2],
    weighted: Matrix<f64>,
    eri: Repulsion,
    _memory: Reservation<'a>,
}

/// One nuclear direction, including both metric transport and orbital response.
#[derive(Debug)]
pub struct Response<'a> {
    /// Explicit fixed-density model overlap/core/Fock matrices and tangents.
    pub explicit: autodiff::response::model::Terms<'a, 2>,
    /// Coupled relaxed spin density, frame and total Fock tangents.
    pub relaxed: coupled::Response<'a>,
    /// Total physical W' for W=sum(P_s F_s P_s), using total P' and F'.
    pub weighted_density: Matrix<f64>,
    /// Stationary energy derivative including effective ions and Pulay, Ha/Bohr.
    pub energy_derivative: f64,
    /// Absolute same-Hamiltonian energy reconstruction discrepancy, Ha.
    pub energy_consistency_change: f64,
    /// Actual independent value/derivative net and raw-term radial comparisons.
    pub refinement: Vec<analytic::Refinement>,
    _memory: Reservation<'a>,
}

impl Reference<'_> {
    /// Converged typed valence state; directional calls do not reconverge it.
    #[must_use]
    pub fn state(&self) -> &super::Uhf<'_> {
        &self.state
    }
    /// Actual fixed radial envelope and convergence controls.
    #[must_use]
    pub fn settings(&self) -> Settings {
        self.settings
    }
    /// Complete native construction/directional admission quotes.
    #[must_use]
    pub fn work_plan(&self) -> WorkPlan {
        self.plan
    }
    /// Common AO metric.
    #[must_use]
    pub fn overlap(&self) -> &Matrix<f64> {
        &self.overlap
    }
    /// Reconstructed physical, unshifted spin Focks.
    #[must_use]
    pub fn fock(&self) -> [&Matrix<f64>; 2] {
        self.fock.each_ref()
    }
    /// Total physical Pulay multiplier, invariant to occupied-frame rotations.
    #[must_use]
    pub fn weighted_density(&self) -> &Matrix<f64> {
        &self.weighted
    }
    /// The same retained unscreened two-electron provider used by SCF/response.
    #[must_use]
    pub fn repulsion(&self) -> &Repulsion {
        &self.eri
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "scf.model.response".into(),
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
            "explicit AO values do not match the retained model reference",
        ));
    }
    Ok(())
}
