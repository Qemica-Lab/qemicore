use super::{Settings, Spin};
use crate::{
    finite_basis::contributed::Metadata,
    uhf::{SpinChannel, UhfResult},
};
use qemicore_common::schema::error_term::Budget;
use qemicore_ints::relativistic::semilocal::analytic;
use qemicore_mol::Occupation;
use qemicore_tensor::workspace::Reservation;

/// Immutable contributed valence reference, not an ordinary HF/gradient state.
/// Its generalized KS eigenvalues are not ionization-energy estimates.
/// Retained funding is released on drop; supplied callback/grid inputs are not
/// retained and must have their own caller-side accounting.
///
/// ```compile_fail
/// fn ordinary(state: &qemicore_scf::model::ks::KohnSham<'_>) {
///     let _: &qemicore_scf::uhf::UhfResult = state;
/// }
/// ```
#[derive(Debug)]
pub struct KohnSham<'ctx> {
    pub(super) state: UhfResult,
    pub(super) model: analytic::Terms,
    pub(super) settings: Settings,
    pub(super) general: Option<crate::model::general::Settings>,
    pub(super) spin: Spin,
    pub(super) contribution: Metadata,
    pub(super) _memory: Reservation<'ctx>,
}

impl KohnSham<'_> {
    /// Total valence-model energy, including effective-ion repulsion, in Ha.
    #[must_use]
    pub fn energy_total(&self) -> f64 {
        self.state.energy_total
    }
    /// Electronic energy including the supplied contribution exactly once, in Ha.
    #[must_use]
    pub fn energy_electronic(&self) -> f64 {
        self.state.energy_electronic
    }
    /// Effective-charge ion repulsion, not physical-Z repulsion, in Ha.
    #[must_use]
    pub fn energy_ion(&self) -> f64 {
        self.state.energy_nuclear
    }
    /// The Kohn–Sham internal stability analysis, when
    /// [`Settings::stability`] asked for one: real rotations on the orbital
    /// Hessian with the term's density kernel, and how many instabilities
    /// were followed to reach this solution.
    #[must_use]
    pub fn stability(&self) -> Option<&crate::stability::Report> {
        self.state.stability.as_ref()
    }
    /// Complete attraction, removed cores, effective charges and radial reports.
    #[must_use]
    pub fn model(&self) -> &analytic::Terms {
        &self.model
    }
    /// Actual native numerical controls and requested callback quota.
    ///
    /// On the general (def2) model the SCF controls, level shift and callback
    /// quota are these; `model.envelope` is the default and is not read
    /// there: [`Self::general`] holds that model's quadrature controls.
    #[must_use]
    pub fn settings(&self) -> Settings {
        self.settings
    }
    /// The general-evaluator controls when the model came from
    /// [`super::general`] (no envelope, s–f projectors); `None` on the
    /// extended-envelope model.
    #[must_use]
    pub fn general(&self) -> Option<crate::model::general::Settings> {
        self.general
    }
    /// Requested closed-shell or independent-spin constraint.
    #[must_use]
    pub fn spin(&self) -> Spin {
        self.spin
    }
    /// Callback identity and exchange fraction captured before iteration.
    #[must_use]
    pub fn contribution(&self) -> Metadata {
        self.contribution
    }
    /// Valence occupations after removal of complete model cores.
    #[must_use]
    pub fn occupation(&self) -> Occupation {
        self.model.hamiltonian.occupation
    }
    /// Alpha valence density and orbitals.
    #[must_use]
    pub fn alpha(&self) -> &SpinChannel {
        &self.state.alpha
    }
    /// Beta valence density and orbitals, including an empty beta channel.
    #[must_use]
    pub fn beta(&self) -> &SpinChannel {
        &self.state.beta
    }
    /// Completed SCF iterations.
    #[must_use]
    pub fn iterations(&self) -> u32 {
        self.state.iterations
    }
    /// Stationarity residual, not an energy-error bound.
    #[must_use]
    pub fn residual(&self) -> f64 {
        self.state.residual
    }
    /// Auxiliary collinear valence determinant S², not a correlated observable.
    #[must_use]
    pub fn s_squared(&self) -> f64 {
        self.state.s_squared
    }
    /// Requested S(S+1), not a measurement.
    #[must_use]
    pub fn s_squared_exact(&self) -> f64 {
        self.state.s_squared_exact
    }
    /// Incomplete heuristic budget; contribution/physical errors remain unknown.
    #[must_use]
    pub fn budget(&self) -> &Budget {
        &self.state.budget
    }
}
