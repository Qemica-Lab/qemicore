//! Vibrational analysis beyond the harmonic approximation.
//!
//! # What this family is, and whom it feeds
//!
//! [`crate::vibrations`] stops at the Hessian: independent oscillators, one
//! frequency each. Everything a vibrational spectroscopist actually measures —
//! fundamentals that sit below their harmonic values, overtones that are not
//! integer multiples, Fermi dyads, Franck–Condon envelopes — lives in the next
//! two orders of the potential and in the relation between two states' modes.
//! This family computes those classically:
//!
//! - [`force_field`] — cubic and quartic force constants by finite differences
//!   of a caller-supplied analytic gradient.
//! - [`vpt2`] — second-order perturbation theory on that force field.
//! - [`gvpt2`] — the same with Fermi resonances found by a detuning window
//!   and, on request, removed from the constants and treated variationally.
//! - [`watson`] — the pure-vibrational Watson Hamiltonian as a typed operator.
//! - [`vscf`] and [`vci`] — the variational classical baseline on it.
//! - [`duschinsky`] — the rotation and displacement between two electronic
//!   states' normal modes, and the Franck–Condon factors that follow.
//! - [`bosonic_resource`] — what simulating the Watson Hamiltonian on qubits
//!   costs, as definitions and exact constructions only.
//! - [`quantum`] — the quantum solvers that consume all of the above,
//!   each behind a solver seam with its classical default: bosonic
//!   Hamiltonian simulation of [`watson::Hamiltonian`] against [`vci`],
//!   Gaussian boson sampling of a [`duschinsky::Duschinsky`] profile against
//!   the exact one, nuclear wavepackets on a force field's surface, and
//!   real-time evolution run under the Trotter bound.
//!
//! It is real vibrational spectroscopy in its own right, and it is the
//! classical input of those quantum solvers.
//!
//! # One convention, stated once
//!
//! Every module works in **dimensionless rectilinear normal coordinates**
//! `q_i = √ω_i · Q_i`, where `Q_i` is the mass-weighted normal coordinate of
//! [`crate::vibrations`] and `ω_i` its harmonic frequency (atomic units inside
//! the square root). A Cartesian displacement is
//! `Δx = Σ_i d_i q_i / √(μ_i ω_i)` with `d_i` the unit Cartesian mode and
//! `μ_i` its reduced mass, exactly as [`crate::vibrations::NormalMode`]
//! reports them. The potential is
//!
//! ```text
//! V = ½ Σ ω_i q_i² + (1/6) Σ φ_ijk q_i q_j q_k + (1/24) Σ φ_ijkl q_i q_j q_k q_l
//! ```
//!
//! with unrestricted sums and fully symmetric constants, so `φ_ijk` *is* the
//! third derivative `∂³V/∂q_i∂q_j∂q_k`. Every energy in this family — `ω`,
//! `φ`, anharmonic constants, VSCF and VCI levels — is in **cm⁻¹**, the unit
//! [`crate::vibrations`] already reports frequencies in. Mass-weighted
//! Duschinsky displacements are the one exception and say so on the field.
//!
//! # What is left out, and how a result says so
//!
//! The Watson Hamiltonian for `J = 0` has two kinetic pieces beyond `½Σ ω p²`:
//! the vibrational angular momentum (Coriolis) coupling `½ Σ μ_αβ π_α π_β` and
//! the mass-dependent pseudopotential `−⅛ Σ μ_αα`. Neither is implemented.
//! Results carry [`OmittedTerm`] values naming exactly what was dropped, so a
//! number never travels without the approximation that produced it.

pub mod bosonic_resource;
pub mod dipole;
pub mod displacements;
pub mod duschinsky;
pub mod ensemble;
pub mod force_field;
pub mod gvpt2;
pub mod hdcpt2;
pub mod ho;
pub mod hybrid;
pub mod intensity;
pub mod partition;
pub mod quantum;
pub mod resonance;
pub mod selected_vci;
pub(crate) mod sparse;
pub mod vci;
pub mod vpt2;
pub mod vscf;
pub mod watson;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;

/// Largest number of vibrational modes any routine in this family accepts.
///
/// The finite-difference force field costs `2M² + 2M + 1` gradients, which at
/// this ceiling is 8321 — already more electronic-structure work than any
/// workflow in this engine schedules — and the cubic and quartic tables grow as
/// `M³`. The ceiling is enforced rather than left to the memory budget because
/// the gradient count, not the storage, is what makes a larger request a
/// mistake.
pub const MAX_MODES: usize = 64;

/// A piece of the exact `J = 0` nuclear Hamiltonian a result does not contain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum OmittedTerm {
    /// The vibrational angular momentum (Coriolis) coupling
    /// `½ Σ_αβ μ_αβ π_α π_β` of the Watson kinetic operator.
    VibrationalAngularMomentum,
    /// Watson's mass-dependent pseudopotential `−⅛ Σ_α μ_αα`.
    WatsonPseudopotential,
    /// Quartic constants `φ_ijkl` with four distinct indices, which the
    /// gradient-difference scheme of [`force_field`] determines only when
    /// [`force_field::Settings::four_mode_quartic`] asks for them.
    FourModeQuartic,
    /// Quintic and higher terms of the potential expansion.
    BeyondQuartic,
    /// The curvature of the true internal coordinates: the expansion is in
    /// rectilinear normal coordinates.
    CurvilinearCoordinates,
}

/// An [`QError::InvalidInput`] for `field`.
pub(crate) fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message: message.into(),
    }
}

/// An [`QError::Unsupported`] naming what and why.
pub(crate) fn unsupported(what: impl Into<String>, hint: &str) -> QError {
    QError::Unsupported {
        what: what.into(),
        hint: Some(hint.into()),
    }
}

/// An [`QError::Numeric`] for `operation`.
pub(crate) fn numeric(operation: &str, message: impl Into<String>) -> QError {
    QError::Numeric {
        operation: operation.into(),
        message: message.into(),
    }
}

/// Eigenvalues (ascending) and eigenvectors of a symmetric matrix of any scale.
///
/// [`eigh`] stops on an absolute off-diagonal threshold that assumes entries
/// of order one. The matrices of this family are in cm⁻¹ and reach `10⁴`, where
/// that threshold sits below round-off and the sweeps would never meet it. So
/// the matrix is divided by its largest element, solved, and the eigenvalues
/// scaled back — the same device [`crate::vibrations`] uses for the opposite
/// reason. Division by one number preserves exact symmetry.
pub(crate) fn eigh_scaled(ctx: &Ctx, matrix: &Matrix<f64>) -> Result<(Vec<f64>, Matrix<f64>)> {
    let scale = matrix.max_abs();
    if !matrix.all_finite() {
        return Err(numeric(
            "anharmonic eigenproblem",
            "matrix contains a non-finite element",
        ));
    }
    if scale == 0.0 {
        return eigh(ctx, matrix);
    }
    let mut unit = matrix.clone();
    for j in 0..unit.cols() {
        for i in 0..unit.rows() {
            unit.set(i, j, unit.get(i, j) / scale);
        }
    }
    let (mut values, vectors) = eigh(ctx, &unit)?;
    for value in &mut values {
        *value *= scale;
    }
    Ok((values, vectors))
}
