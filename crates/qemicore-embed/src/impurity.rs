//! The Anderson impurity model with a discretised bath, its
//! exact-diagonalisation solver and the hand-off of an impurity problem to the
//! quantum stack.
//!
//! The model, the solver and the [`ImpuritySolver`] seam live in
//! `qemicore_wannier` ([`qemicore_wannier::solver`] and
//! [`qemicore_wannier::active_ed`]), below this crate, so that both DMFT loops
//! — this crate's [`crate::dmft`] and `qemicore_wannier::dmft` — call one
//! solver through one seam. They are re-exported here unchanged, and this
//! module keeps what needs the molecular pipeline: [`handoff`], which wraps
//! the impurity's Hamiltonian ([`ImpurityModel::hamiltonian`], the impurity
//! as orbital 0 and the single two-electron integral `(00|00) = U`) as the
//! [`QuantumRegion`] the molecular pipeline produces, with its size and the
//! classical energy beside it.
//!
//! See [`qemicore_wannier::active_ed`] for the solver: the sector search, the
//! continued fractions of the Green's function on the Matsubara axis, the
//! self-energy by Dyson's equation with the discrete bath, and its limits.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_corr::casci::Sector;
use qemicore_tensor::complex::Complex;
use qemicore_tensor::dense::Matrix;

pub use qemicore_wannier::active_ed::{
    DENSE_SECTOR, EdSettings, ExactDiagonalisation, GROUND_STEPS, MAX_ORBITALS,
    MAX_SECTOR_DETERMINANTS, PARALLEL_DIMENSION, SINGLET_TOLERANCE, run, sector_determinants,
    workspace_bytes,
};
pub use qemicore_wannier::solver::{ImpurityModel, ImpuritySolution, ImpuritySolver, Matsubara};

use crate::pipeline::QuantumRegion;
use crate::scf::{self, ScfSettings};

/// An impurity problem as the quantum stack is handed it.
#[derive(Debug, Clone)]
pub struct Handoff {
    /// The Hamiltonian, its sector and its mean-field energy, in the shape
    /// the molecular pipeline produces. Its orbitals are the impurity and
    /// bath orbitals themselves.
    pub region: QuantumRegion,
    /// The ground sector.
    pub sector: Sector,
    /// Spatial orbitals: one impurity and the bath.
    pub orbitals: usize,
    /// Spin orbitals, which is the qubit count under a Jordan–Wigner
    /// encoding.
    pub spin_orbitals: usize,
    /// Determinants of the ground sector.
    pub determinants: usize,
    /// The classical solver's ground-state energy of `region.hamiltonian` in
    /// that sector: what a quantum solver is judged against.
    pub exact_energy: f64,
    /// The classical solver that produced `exact_energy`.
    pub solver: &'static str,
}

pub(crate) fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

/// `1/z`.
pub(crate) fn reciprocal(z: Complex) -> Complex {
    let norm = z.norm_sqr();
    Complex::new(z.re / norm, -z.im / norm)
}

/// The impurity problem as the quantum stack consumes it: the Hamiltonian
/// over the impurity and bath orbitals in the ground sector `solution`
/// found, with the classical ground-state energy beside it.
///
/// # Errors
/// [`QError::Unsupported`] for an open-shell ground sector — the region
/// object carries the energy of a closed-shell determinant, and
/// [`ImpurityModel::hamiltonian`] is the Hamiltonian without one;
/// [`QError::ScfNoConvergence`] or [`QError::Numeric`] when that
/// determinant's Hartree–Fock does not converge; [`QError::InvalidInput`]
/// for a malformed model.
pub fn handoff(
    ctx: &Ctx,
    model: &ImpurityModel,
    solution: &ImpuritySolution,
    settings: ScfSettings,
) -> Result<Handoff> {
    model.validate()?;
    let n = model.orbitals();
    let sector = *solution.sectors.first().ok_or_else(|| {
        invalid(
            "embed.impurity.solution",
            "the solution names no ground sector".into(),
        )
    })?;
    if sector.alpha != sector.beta {
        return Err(QError::Unsupported {
            what: format!(
                "a quantum region for an open-shell impurity ground sector ({} up, {} down)",
                sector.alpha, sector.beta
            ),
            hint: Some(
                "the region carries a closed-shell mean-field energy; take the Hamiltonian from \
                 ImpurityModel::hamiltonian and the sector from the solution"
                    .into(),
            ),
        });
    }
    let hamiltonian = model.hamiltonian();
    let mean_field = scf::solve(
        ctx,
        "embed/impurity/region-scf",
        &hamiltonian.one_body,
        sector.alpha,
        None,
        settings,
        &mut |density| scf::hartree_fock_term(ctx, &hamiltonian.two_body, density),
    )?;
    Ok(Handoff {
        region: QuantumRegion {
            hamiltonian,
            orbitals: Matrix::identity(n),
            alpha: sector.alpha,
            beta: sector.beta,
            frozen_orbitals: 0,
            classical_energy: 0.0,
            mean_field_energy: mean_field.energy,
            window: None,
        },
        sector,
        orbitals: n,
        spin_orbitals: 2 * n,
        determinants: qemicore_wannier::active_ed::dimension(n, sector)?,
        exact_energy: solution.ground_energy,
        solver: solution.solver,
    })
}
