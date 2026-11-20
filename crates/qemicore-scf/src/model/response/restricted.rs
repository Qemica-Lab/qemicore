//! Reusable native restricted valence response, not an unrestricted substitution.
//! Physical atoms, model cores and the fixed finest radial mesh stay unchanged.
use super::{consistent, invalid};
use crate::cphf::directional as coupled;
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::{
    Repulsion, autodiff,
    relativistic::semilocal::{Site, analytic},
};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

pub use super::{REFERENCE_BYTES, RESPONSE_BYTES, Settings, WorkPlan};
mod build;
mod directional;
pub mod hessian;

/// Validate and price a restricted model reference and each nuclear direction.
/// No SCF, radial quadrature or response solve; a quote is not a root certificate.
/// Inputs are caller-owned. Reference and response output stay charged until drop.
///
/// # Errors
/// Inherits native AD/model domain, setting, memory and cancellation checks.
/// Requires positive equal valence occupations fitting the AO dimension.
pub fn work_plan(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: Settings,
) -> Result<WorkPlan> {
    super::plan::for_family(ctx, mol, basis, sites, settings, true)
}

/// Fixed actual controls: native RHF, core guess, unscreened ERIs and no rescue.
#[must_use]
pub fn scf_settings() -> crate::ScfSettings {
    let mut controls = crate::model::scf_settings(crate::model::Settings {
        convergence: 1e-11,
        max_iterations: 200,
        linear_dependency_threshold: 1e-10,
        ..Default::default()
    });
    controls.keep_integrals = true;
    controls
}

/// One stationary full-rank restricted valence state, with its native operator.
/// Not an ordinary all-electron state, stability certificate or public job.
#[derive(Debug)]
pub struct Reference<'a> {
    ctx: &'a Ctx,
    mol: &'a Molecule,
    basis: &'a BasisSet,
    sites: &'a [Site<'a>],
    settings: Settings,
    plan: WorkPlan,
    state: crate::rhf::analytic_model::ModelRhfResult,
    overlap: Matrix<f64>,
    core: Matrix<f64>,
    fock: Matrix<f64>,
    weighted: Matrix<f64>,
    eri: Repulsion,
    _memory: Reservation<'a>,
}

/// One restricted nuclear response, with separately retained output ownership.
#[derive(Debug)]
pub struct Response<'a> {
    /// Model-specific fixed-density AO values and nuclear tangents.
    pub explicit: autodiff::response::model::Terms<'a, 1>,
    /// Restricted spin-summed density and transported frame/Fock response.
    pub relaxed: coupled::Response<'a>,
    /// Full derivative of the physical multiplier W=PFP/2.
    pub weighted_density: Matrix<f64>,
    /// Stationary total energy derivative including effective ions and Pulay.
    pub energy_derivative: f64,
    /// Absolute same-Hamiltonian energy reconstruction discrepancy, Ha.
    pub energy_consistency_change: f64,
    /// Complete independent value/first net and raw-term radial comparisons.
    pub refinement: Vec<analytic::Refinement>,
    _memory: Reservation<'a>,
}

impl Reference<'_> {
    /// Distinct model result. Its ERI option is empty; this reference owns it.
    #[must_use]
    pub fn state(&self) -> &crate::rhf::analytic_model::ModelRhfResult {
        &self.state
    }
    /// Fixed radial envelope and first-order convergence controls.
    #[must_use]
    pub fn settings(&self) -> Settings {
        self.settings
    }
    /// Complete reference and directional admission quotes.
    #[must_use]
    pub fn work_plan(&self) -> WorkPlan {
        self.plan
    }
    /// Reference AO metric.
    #[must_use]
    pub fn overlap(&self) -> &Matrix<f64> {
        &self.overlap
    }
    /// Physical unshifted restricted Fock.
    #[must_use]
    pub fn fock(&self) -> &Matrix<f64> {
        &self.fock
    }
    /// Physical spin-summed multiplier PFP/2.
    #[must_use]
    pub fn weighted_density(&self) -> &Matrix<f64> {
        &self.weighted
    }
    /// Same unscreened provider used by the reference and every response.
    #[must_use]
    pub fn repulsion(&self) -> &Repulsion {
        &self.eri
    }
}
