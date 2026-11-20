//! Mixed nuclear derivatives of fixed-weight HF and hybrid integral Lagrangians.
//!
//! These are explicit integral derivatives, not a relaxed SCF Hessian.

use super::{evaluate, invalid, validate, validate_weights};
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, dual::HyperDual, workspace::Reservation};

mod model;
pub use model::{
    MODEL_WORKSPACE_BYTES, hybrid_model_lagrangian, rhf_model_lagrangian, uhf_model_lagrangian,
};

/// Twice the first-order kernel storage: each hyper-dual holds four f64s.
pub const WORKSPACE_BYTES: u64 = 32 << 20;

/// Evaluate the fixed-P,W Lagrangian and its two first and mixed derivatives.
///
/// The two dimensionless Cartesian directions move basis and nuclear centers
/// together, with zero mixed input curvature. The mixed channel is Ha/Bohr²;
/// equal directions give a second derivative, without a factorial factor.
/// All ordered quartets are streamed through native hyper-dual value kernels.
/// No finite differences, screening, derivative ERI tensor or SCF solve is used.
/// To obtain an energy Hessian, the caller must add density and energy-weighted
/// density response consistent with this all-electron unscreened Hamiltonian.
///
/// # Errors
/// Inherits [`super::validate`] bounds and weight validation. Refuses malformed
/// or nonfinite seeds/channels, cancellation and insufficient kernel storage.
pub fn rhf_lagrangian(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    weighted_density: &Matrix<f64>,
    first: &[[f64; 3]],
    second: &[[f64; 3]],
) -> Result<HyperDual> {
    ctx.check_cancelled()?;
    validate(mol, basis)?;
    validate_weights(basis, density, weighted_density)?;
    for direction in [first, second] {
        if direction.len() != mol.len() || direction.iter().flatten().any(|x| !x.is_finite()) {
            return Err(invalid("one finite Cartesian seed is required per atom"));
        }
    }
    let _workspace = Reservation::new(ctx, WORKSPACE_BYTES)?;
    let positions: Vec<_> = mol
        .atoms
        .iter()
        .zip(first)
        .zip(second)
        .map(|((atom, a), b)| {
            let p = [atom.position.x, atom.position.y, atom.position.z];
            [0, 1, 2].map(|d| HyperDual::directions(p[d], a[d], b[d]))
        })
        .collect();
    let value = evaluate(ctx, mol, basis, density, weighted_density, &positions, None)?;
    if ![
        value.value.value,
        value.value.derivative,
        value.derivative.value,
        value.derivative.derivative,
    ]
    .iter()
    .all(|x| x.is_finite())
    {
        return Err(invalid("nonfinite mixed AD contraction"));
    }
    Ok(value)
}

/// Evaluate the fixed-spin-density UHF Lagrangian and mixed nuclear derivative.
///
/// `P = Pa + Pb`, `Gamma_abcd = (P_ab P_cd - Pa_ac Pa_bd - Pb_ac Pb_bd)/2`.
/// Each spin density has unit occupation per orbital. `weighted_density` is the
/// SUM of the two spin energy-weighted densities. All weights are held fixed;
/// they need not be idempotent or stationary. The value is the constrained
/// Lagrangian, not the energy: add `W:S` to recover the fixed-density energy.
///
/// Like [`rhf_lagrangian`], this streams one unscreened hyper-dual shell traversal
/// with no numerical differences or derivative ERI tensor. A relaxed UHF
/// Hessian additionally needs both spin-density and weighted-density response
/// on the same Hamiltonian. This function does not solve or certify that root.
///
/// # Errors
/// Inherits [`rhf_lagrangian`] domain, seed, symmetry, memory and cancellation
/// checks, applied separately to both spin densities. The same 32 MiB workspace
/// covers the bounded total-density matrix and all hyper-dual kernel storage.
pub fn uhf_lagrangian(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    densities: [&Matrix<f64>; 2],
    weighted_density: &Matrix<f64>,
    first: &[[f64; 3]],
    second: &[[f64; 3]],
) -> Result<HyperDual> {
    hybrid_lagrangian(
        ctx,
        mol,
        basis,
        densities,
        weighted_density,
        first,
        second,
        1.,
    )
}

/// Evaluate the integral part of a fixed-density hybrid nuclear Lagrangian.
///
/// `P = Pa + Pb` and
/// `Gamma_abcd = (P_ab P_cd - a_x (Pa_ac Pa_bd + Pb_ac Pb_bd))/2`.
/// The finite exact-exchange fraction `a_x` is fixed in `[0, 1]`, not
/// differentiated. The returned value is `E_nuc + P:h + Gamma:ERI - W:S`,
/// with two first nuclear derivatives and their mixed derivative. Spin weights
/// have unit occupation; `W` is the total supplied physical Pulay multiplier,
/// held fixed like both densities. No idempotency or stationarity is assumed.
///
/// A fraction of one preserves the UHF arithmetic. Zero omits exchange.
/// This is NOT a complete KS energy/Hessian: the caller must add explicit XC
/// energy/grid mixed derivatives and relaxed spin-density/Pulay response from
/// the same functional, quadrature and reference. It performs no SCF solve,
/// screening, finite difference or derivative four-index allocation.
///
/// # Errors
/// Inherits [`uhf_lagrangian`] domain, weight, seed, memory and cancellation
/// checks, additionally rejecting nonfinite or out-of-range fractions.
pub fn hybrid_lagrangian(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    densities: [&Matrix<f64>; 2],
    weighted_density: &Matrix<f64>,
    first: &[[f64; 3]],
    second: &[[f64; 3]],
    exact_exchange: f64,
) -> Result<HyperDual> {
    ctx.check_cancelled()?;
    if !exact_exchange.is_finite() || !(0.0..=1.0).contains(&exact_exchange) {
        return Err(qemicore_common::QError::InvalidInput {
            field: "autodiff.second.exact_exchange".into(),
            message: "a finite fixed exact-exchange fraction in [0, 1] is required".into(),
        });
    }
    validate(mol, basis)?;
    for density in densities {
        validate_weights(basis, density, weighted_density)?;
    }
    for direction in [first, second] {
        if direction.len() != mol.len() || direction.iter().flatten().any(|x| !x.is_finite()) {
            return Err(invalid("one finite Cartesian seed is required per atom"));
        }
    }
    let _workspace = Reservation::new(ctx, WORKSPACE_BYTES)?;
    let density = densities[0].axpy(1., densities[1])?;
    if !density.all_finite() {
        return Err(invalid("nonfinite total spin density"));
    }
    let positions: Vec<_> = mol
        .atoms
        .iter()
        .zip(first)
        .zip(second)
        .map(|((atom, a), b)| {
            let p = [atom.position.x, atom.position.y, atom.position.z];
            [0, 1, 2].map(|d| HyperDual::directions(p[d], a[d], b[d]))
        })
        .collect();
    let [pa, pb] = densities;
    let value = super::evaluate_contracted(
        ctx,
        mol,
        basis,
        &density,
        weighted_density,
        &positions,
        None,
        |[a, b, c, d]| {
            let coulomb = 0.5 * density.get(a, b) * density.get(c, d);
            if exact_exchange == 0.0 {
                coulomb
            } else {
                coulomb
                    - (0.5 * exact_exchange)
                        * (pa.get(a, c) * pa.get(b, d) + pb.get(a, c) * pb.get(b, d))
            }
        },
    )?;
    if ![
        value.value.value,
        value.value.derivative,
        value.derivative.value,
        value.derivative.derivative,
    ]
    .iter()
    .all(|x| x.is_finite())
    {
        return Err(invalid("nonfinite mixed HF/hybrid AD contraction"));
    }
    Ok(value)
}

#[cfg(test)]
mod tests;
