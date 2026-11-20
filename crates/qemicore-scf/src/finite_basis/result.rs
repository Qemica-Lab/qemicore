//! Supplied-Hamiltonian results are deliberately not molecular SCF references.
use crate::{rhf, rohf, stability::Report, uhf};
use qemicore_common::schema::error_term::Budget;
use qemicore_mol::Occupation;
use qemicore_tensor::dense::Matrix;

/// RHF state of a supplied finite-basis Hamiltonian, without Gaussian exports.
/// There is no implicit conversion to a molecular reference whose downstream
/// properties could reconstruct a different Hamiltonian.
/// ```compile_fail
/// fn molecular(r: qemicore_scf::finite_basis::RhfResult) {
///     let _: qemicore_scf::rhf::RhfResult = r;
/// }
/// ```
#[derive(Debug, Clone)]
pub struct RhfResult {
    /// Total energy, in Hartree.
    pub energy_total: f64,
    /// Electronic energy, in Hartree.
    pub energy_electronic: f64,
    /// Supplied density-independent energy, in Hartree; not inferred nuclei.
    pub energy_constant: f64,
    /// Native Fock energies in Hartree, occupied first, ascending within each
    /// occupied/virtual block. Non-Aufbau roots need not be globally ordered.
    pub orbital_energies: Vec<f64>,
    /// Metric-orthonormal coefficient columns in the input basis.
    pub coefficients: Matrix<f64>,
    /// Spin-summed converged density.
    pub density: Matrix<f64>,
    /// Completed outer iterations.
    pub iterations: u32,
    /// SCF stationarity residual, not an energy-error bound.
    pub residual: f64,
    /// Doubly occupied orbitals.
    pub n_occupied: usize,
    /// Explicitly partial heuristic budget.
    pub budget: Budget,
    /// Requested real-reference stability diagnostics, if evaluated.
    pub stability: Option<Report>,
}

impl RhfResult {
    pub(crate) fn from_native(r: rhf::RhfResult) -> Self {
        Self {
            energy_total: r.energy_total,
            energy_electronic: r.energy_electronic,
            energy_constant: r.energy_nuclear,
            orbital_energies: r.orbital_energies,
            coefficients: r.coefficients,
            density: r.density,
            iterations: r.iterations,
            residual: r.residual,
            n_occupied: r.n_occupied,
            budget: r.budget,
            stability: r.stability,
        }
    }
}

/// UHF state of a supplied finite-basis Hamiltonian.
/// ```compile_fail
/// fn molecular(r: qemicore_scf::finite_basis::UhfResult) {
///     let _: qemicore_scf::uhf::UhfResult = r;
/// }
/// ```
#[derive(Debug, Clone)]
pub struct UhfResult {
    /// Total energy, in Hartree.
    pub energy_total: f64,
    /// Electronic energy, in Hartree.
    pub energy_electronic: f64,
    /// Supplied density-independent energy, in Hartree.
    pub energy_constant: f64,
    /// Alpha spin orbital/density data in the input basis.
    pub alpha: uhf::SpinChannel,
    /// Beta spin orbital/density data in the input basis.
    pub beta: uhf::SpinChannel,
    /// Completed outer iterations.
    pub iterations: u32,
    /// SCF stationarity residual, not an energy-error bound.
    pub residual: f64,
    /// Determinant expectation of S squared.
    pub s_squared: f64,
    /// S(S+1) for the supplied spin occupation.
    pub s_squared_exact: f64,
    /// Explicitly partial heuristic budget.
    pub budget: Budget,
    /// Requested stability diagnostics, if evaluated.
    pub stability: Option<Report>,
}

impl UhfResult {
    pub(crate) fn from_native(r: uhf::UhfResult) -> Self {
        Self {
            energy_total: r.energy_total,
            energy_electronic: r.energy_electronic,
            energy_constant: r.energy_nuclear,
            alpha: r.alpha,
            beta: r.beta,
            iterations: r.iterations,
            residual: r.residual,
            s_squared: r.s_squared,
            s_squared_exact: r.s_squared_exact,
            budget: r.budget,
            stability: r.stability,
        }
    }
}

/// Shared-orbital ROHF state of a supplied finite-basis Hamiltonian.
/// ```compile_fail
/// fn molecular(r: qemicore_scf::finite_basis::RohfResult) {
///     let _: qemicore_scf::rohf::RohfResult = r;
/// }
/// ```
#[derive(Debug, Clone)]
pub struct RohfResult {
    /// Total energy, in Hartree.
    pub energy_total: f64,
    /// Electronic energy, in Hartree.
    pub energy_electronic: f64,
    /// Supplied density-independent energy, in Hartree.
    pub energy_constant: f64,
    /// Convention-dependent effective-Fock eigenvalues, in Hartree.
    pub orbital_energies: Vec<f64>,
    /// Shared spatial coefficient columns in the input basis.
    pub coefficients: Matrix<f64>,
    /// Alpha converged density.
    pub density_alpha: Matrix<f64>,
    /// Beta converged density.
    pub density_beta: Matrix<f64>,
    /// Completed outer iterations.
    pub iterations: u32,
    /// SCF stationarity residual, not an energy-error bound.
    pub residual: f64,
    /// Explicit spin occupation.
    pub occupation: Occupation,
    /// Explicitly partial heuristic budget.
    pub budget: Budget,
    /// Requested stability diagnostics, if evaluated.
    pub stability: Option<Report>,
}

impl RohfResult {
    pub(crate) fn from_native(r: rohf::RohfResult) -> Self {
        Self {
            energy_total: r.energy_total,
            energy_electronic: r.energy_electronic,
            energy_constant: r.energy_nuclear,
            orbital_energies: r.orbital_energies,
            coefficients: r.coefficients,
            density_alpha: r.density_alpha,
            density_beta: r.density_beta,
            iterations: r.iterations,
            residual: r.residual,
            occupation: r.occupation,
            budget: r.budget,
            stability: r.stability,
        }
    }
}
