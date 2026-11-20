//! Exchange–correlation of a non-collinear spin density in the local spin
//! frame.
//!
//! At each grid point the spin-density matrix is diagonal in the frame whose
//! axis is the local magnetisation direction `m̂ = m/|m|` (von Barth and Hedin
//! 1972; Kübler et al. 1988). Its eigenvalues are the local spin densities
//!
//! `n↑ = (n + s)/2`, `n↓ = (n − s)/2`, `s = ±|m|`,
//!
//! which are handed to the collinear spin-polarised evaluation of
//! [`crate::xc`] (gradients, divergence and core correction exactly as for a
//! collinear run). That gives the energy and the two local potentials
//! `v↑, v↓`, which are rotated back:
//!
//! `v = (v↑ + v↓)/2`, `B = (v↑ − v↓)/2 · m/s`,
//!
//! the scalar potential and the field of [`super::spinor::SpinPotential`].
//! For a local functional this is exact: the energy depends on `n` and `|m|`
//! only and `B = ∂e/∂m`. For a gradient-corrected functional it is the
//! approximation of the Quantum ESPRESSO implementation (`compute_rho.f90`,
//! `gradcorr.f90`): the gradients are those of the local-frame densities, so
//! the gradient of the direction `m̂` itself is not seen.
//!
//! # The sign of `s`
//!
//! With no fixed axis `s = |m|`, which has a kink wherever `m` passes through
//! zero; a gradient-corrected functional differentiates that kink. When every
//! starting moment lies along one axis `u` (parallel or antiparallel) the
//! cycle fixes that axis and takes `s = sign(m·u)|m|`, so a collinear
//! arrangement in any direction gives exactly the up and down densities of a
//! collinear run. This is Quantum ESPRESSO's "sign feature" (`compute_ux.f90`
//! sets it when the starting moments are parallel; here antiparallel ones
//! count too, since that is what collinear means). For a local functional the
//! sign changes nothing: the functional is symmetric under exchange of the two
//! spins.
//!
//! # Vanishing magnetisation
//!
//! Where `|m| ≤` [`VANISHING_MAGNETISATION`] the direction is undefined and the
//! field is set to zero, as Quantum ESPRESSO does with the same threshold.
//! There `v↑ − v↓` is itself of order `|m|` (the local densities differ by
//! `|m|`), so the field is continuous through the cut to within that
//! threshold times the spin stiffness of the functional.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_dft::functional::Functional;

use super::spinor::SpinPotential;
use crate::{
    basis::{Cell, DenseGrid, dot, invalid},
    xc,
};

/// Magnetisation magnitude, in electrons per Bohr³, at or below which a grid
/// point carries no exchange–correlation field (Quantum ESPRESSO,
/// `gradcorr.f90`: `amag > 1.d-12`).
pub const VANISHING_MAGNETISATION: f64 = 1e-12;

/// The exchange–correlation part of a non-collinear state.
pub(crate) struct Evaluated {
    /// `E_xc` in Hartree.
    pub(crate) energy: f64,
    /// `v` and `B`, exchange–correlation only.
    pub(crate) potential: SpinPotential,
}

/// The signed local magnetisation `s` at every grid point.
pub(crate) fn signed_magnitude(magnetisation: &[Vec<f64>; 3], axis: Option<[f64; 3]>) -> Vec<f64> {
    let [x, y, z] = magnetisation;
    (0..x.len())
        .map(|j| {
            let m = [x[j], y[j], z[j]];
            let magnitude = dot(m, m).sqrt();
            match axis {
                Some(u) if dot(m, u) < 0.0 => -magnitude,
                _ => magnitude,
            }
        })
        .collect()
}

/// The local-frame spin densities `n↑ = (n + s)/2` and `n↓ = (n − s)/2` of
/// the charge `density` and the signed magnitude `signed`
/// ([`signed_magnitude`]): what the collinear evaluation is handed, and what
/// the strain derivative of the exchange–correlation energy is taken of.
pub(crate) fn local_densities(density: &[f64], signed: &[f64]) -> [Vec<f64>; 2] {
    let up: Vec<f64> = density
        .iter()
        .zip(signed)
        .map(|(r, s)| 0.5 * (r + s))
        .collect();
    let down: Vec<f64> = density
        .iter()
        .zip(signed)
        .map(|(r, s)| 0.5 * (r - s))
        .collect();
    [up, down]
}

/// Evaluate `functional` for the charge `density` and `magnetisation` (plus an
/// optional core density, unpolarised) in the local spin frame.
#[allow(clippy::too_many_arguments)] // The functional, the geometry and the fields it is evaluated on.
pub(crate) fn evaluate(
    ctx: &Ctx,
    functional: &dyn Functional,
    cell: &Cell,
    grid: &DenseGrid,
    density: &[f64],
    magnetisation: &[Vec<f64>; 3],
    core: Option<&[f64]>,
    axis: Option<[f64; 3]>,
) -> Result<Evaluated> {
    let n = grid.len();
    if density.len() != n || magnetisation.iter().any(|m| m.len() != n) {
        return Err(invalid(
            "pw.density",
            "the charge and the three magnetisation components must each have one value per grid point",
        ));
    }
    let signed = signed_magnitude(magnetisation, axis);
    let evaluated = xc::evaluate_part(
        ctx,
        functional,
        cell,
        grid,
        &local_densities(density, &signed),
        core,
    )?;
    let (v_up, v_down) = (&evaluated.potential[0], &evaluated.potential[1]);
    let scalar: Vec<f64> = v_up
        .iter()
        .zip(v_down)
        .map(|(a, b)| 0.5 * (a + b))
        .collect();
    let field: [Vec<f64>; 3] = std::array::from_fn(|axis| {
        (0..n)
            .map(|j| {
                if signed[j].abs() > VANISHING_MAGNETISATION {
                    0.5 * (v_up[j] - v_down[j]) * magnetisation[axis][j] / signed[j]
                } else {
                    0.0
                }
            })
            .collect()
    });
    Ok(Evaluated {
        energy: evaluated.energy,
        potential: SpinPotential { scalar, field },
    })
}
