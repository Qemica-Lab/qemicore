//! Plane-wave result blocks of the linear-response and spinor engines:
//! density-functional perturbation theory at Γ (`PlaneWaveResult::dfpt`)
//! and the non-collinear, optionally spin–orbit-coupled ground state
//! (`PlaneWaveResult::noncollinear`).
//!
//! Plain numbers only: this crate sits below `qemicore_pw::dfpt` and
//! `qemicore_pw::noncollinear` and cannot name their types. Both blocks are
//! additive: absent, key and all, from every document that does not ask for
//! them, so no other result moves.

use serde::{Deserialize, Serialize};

/// How one perturbation of a DFPT run converged.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DfptConvergence {
    /// `d/dk x`, `field x`, ….
    pub perturbation: String,
    /// Response cycles.
    pub iterations: u32,
    /// Final `∫|Δn_out − Δn_in|`; zero for a `d/dk` solve.
    pub density_residual: f64,
    /// Largest conjugate-gradient residual norm of the final cycle.
    pub solver_residual: f64,
    /// Conjugate-gradient iterations over all cycles and states.
    pub solver_iterations: u64,
}

/// The response of an insulating plane-wave ground state to a homogeneous
/// electric field at `q = Γ` (`qemicore_pw::dfpt`). Cartesian,
/// dimensionless and in elementary charges.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DfptResult {
    /// The level of theory, stated.
    pub theory: String,
    /// What asked for it: `"dielectric"` (`cell.dielectric.method =
    /// "dfpt"`) or `"phonons"` (`cell.phonons.born = "dfpt"`, the charges
    /// and `ε∞` the non-analytic term used).
    pub requested_by: String,
    /// The electronic (clamped-ion) dielectric tensor `ε∞`.
    pub epsilon_infinity: [[f64; 3]; 3],
    /// Eigenvalues of `epsilon_infinity`, ascending.
    pub principal: [f64; 3],
    /// Born effective charges `Z*_κ,γβ` per atom, field index first, in
    /// result site order.
    pub born_charges: Vec<[[f64; 3]; 3]>,
    /// The charge sum rule's defect, largest `|Σ_κ Z*_κ,γβ|`: nothing is
    /// imposed.
    pub neutrality_defect: f64,
    /// Smallest direct gap over the k points that carry an empty band,
    /// Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direct_gap_ha: Option<f64>,
    /// Largest `‖(H − ε_v)ψ_v‖` of the occupied states after their subspace
    /// rotation, Hartree.
    pub ground_residual: f64,
    /// Every perturbation, in the order solved.
    pub convergence: Vec<DfptConvergence>,
    /// What the results neither contain nor estimate, verbatim.
    pub omitted: Vec<String>,
}

/// What a non-collinear plane-wave ground state says about its spin
/// (`cell.spin = "noncollinear"`). Moments in Bohr magnetons, Cartesian.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct NoncollinearResult {
    /// Whether spin–orbit coupling was in the Hamiltonian.
    pub spin_orbit: bool,
    /// The pseudopotential collection the run loaded: the fully
    /// relativistic set with spin–orbit coupling, the scalar-relativistic
    /// one without.
    pub collection: String,
    /// The starting moment of every atom, as resolved.
    pub initial_moments: Vec<[f64; 3]>,
    /// `∫m`.
    pub magnetisation: [f64; 3],
    /// `|∫m|`.
    pub magnitude: f64,
    /// `∫|m|`.
    pub absolute_magnetisation: f64,
    /// `∫m` over a sphere around every atom, in site order.
    pub site_moments: Vec<[f64; 3]>,
    /// The radius of those spheres, Bohr.
    pub site_radius_bohr: f64,
    /// The axis the local-frame sign is taken along, when every starting
    /// moment lies along one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantisation_axis: Option<[f64; 3]>,
    /// Whether the run was held time-reversal invariant (spin–orbit
    /// coupling with every starting moment zero).
    pub time_reversal_invariant: bool,
}
