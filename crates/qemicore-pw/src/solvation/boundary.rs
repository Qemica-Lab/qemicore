//! The isolated-boundary correction of a charged solute in a periodic cell
//! with a continuum: the point-countercharge (PCC) scheme of Dabo et al.
//! extended to a dielectric by Andreussi and Marzari (2014), applied to
//! the electrostatic solvation energy at a converged density.
//!
//! # Why a correction is needed
//!
//! A cell of charge `q` is neutralised by a uniform background, and the
//! periodic generalised Poisson equation polarises that background and the
//! images as well as the solute. The electrostatic solvation energy of
//! [`super::poisson::solve`] then carries an error that decays only as
//! `1/L`: to leading order `(α₀q²/2L)(1 − 1/ε₀)`, the vacuum Madelung term
//! less its screened counterpart (Andreussi and Marzari, eq. 69), about
//! 0.15 Hartree for a monovalent ion in a 9 Bohr cube.
//!
//! # The scheme
//!
//! The isolated potential is the periodic one plus the potential of a point
//! countercharge expansion (eq. 81): with `r` measured from the solute's
//! centre and `q_t`, `d_t`, `Q_t` the charge, dipole and second moment of the
//! total (solute plus polarisation) charge,
//!
//! `Δ(r) = α₀q_t/L − (2π/3L³)(q_t r² − 2 d_t·r + Q_t)` (cubic cell).
//!
//! Writing the isolated potential as `φ = φ_c + Δ` with `φ_c` periodic, the
//! isolated equation `−∇·ε∇φ = 4πρ` becomes the periodic one
//!
//! `−∇·ε∇φ_c = 4π(ρ − ε q_t/Ω) + ∇ε·∇Δ`, `q_t = q/ε₀`
//!
//! (`∇²Δ = −4πq_t/Ω`). The background is now proportional to `ε`, so it
//! polarises nowhere but at the interface, and the field of the images,
//! `∇Δ = −(4π/3L³)(q_t r − d_t)`, enters only where `ε` varies: both
//! spurious polarisations of the periodic solution (the paper's NCB and
//! periodic terms) are removed rather than estimated. The source is
//! localised at the cavity, its cell sum vanishes when the box holds the
//! whole dielectric transition (Gauss's law gives `q_t = q/ε₀`), and the
//! dipole `d_t` it depends on is iterated to self-consistency (it changes
//! the source at `O(L⁻³)`, so a few solves suffice).
//!
//! The isolated electrostatic solvation energy is then
//! `½∫ρ(φ_c + Δ) − ½∫ρ(φ₀ + Δ₀)`, the second term the isolated vacuum
//! energy of the same charge (`Δ₀` built from the solute's own moments; its
//! difference from the periodic vacuum energy is the Makov–Payne
//! expression), and the correction reported is its difference from the
//! periodic solvation energy. The remaining error is `O(L⁻⁵)` as for
//! Makov–Payne, plus whatever part of the dielectric transition the box
//! cuts off (reported as the charge the source misses).
//!
//! # Scope
//!
//! The correction is evaluated once at a converged density and is not part
//! of the self-consistent potential: the density relaxation it would cause
//! is second order, and Andreussi and Marzari found the a posteriori
//! (Makov–Payne) and self-consistent (PCC) energies of a solvated pyridine
//! cation "almost exactly on top of each other". Forces do not include it.
//! Only cubic cells are supported (the quadratic coefficient `2π/3L³` is the
//! cubic one) and an electrolyte, which neutralises the cell itself, needs
//! no correction.

use qemicore_common::Result;
use qemicore_tensor::reduce;

use super::poisson::{FieldOps, Medium, conjugate_gradients};

/// Madelung constant of a point charge in a neutralising background on the
/// simple cubic lattice (the Wigner-lattice value of
/// [`crate::corrections`]).
pub const CUBIC_MADELUNG: f64 = 2.837_297_479;

/// Most solves of the dipole self-consistency.
const MAX_DIPOLE_CYCLES: usize = 30;

/// The dipole of the total charge is converged when it moves by less than
/// this, in elementary charges times Bohr.
const DIPOLE_TOLERANCE: f64 = 1e-9;

/// The geometry of a cubic cell and the solute's centre.
#[derive(Debug, Clone)]
pub struct Frame {
    /// Side of the cube, Bohr.
    pub side: f64,
    /// Displacement of every grid point from the solute's centre, minimum
    /// image, Bohr.
    pub displacement: Vec<[f64; 3]>,
}

/// The correction and its ingredients, in Hartree atomic units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Correction {
    /// The isolated minus the periodic electrostatic solvation energy: what
    /// to add to the periodic one.
    pub energy: f64,
    /// The leading term `(α₀q²/2L)(1/ε₀ − 1)`, for reference.
    pub monopole: f64,
    /// Isolated electrostatic solvation energy.
    pub isolated: f64,
    /// The cell sum of the source divided by 4π: the polarisation charge the
    /// box does not hold, in elementary charges (zero when the transition
    /// fits).
    pub lost_charge: f64,
    /// Dipole of the total charge, `d_t`.
    pub dipole: [f64; 3],
    /// Conjugate-gradient iterations over all solves.
    pub iterations: u32,
    /// `(1/8π)⟨r, (−∇²)⁻¹r⟩` of the last solve, Hartree.
    pub error: f64,
}

/// The isolated-boundary correction of the solute charge `charge` (ions
/// positive) in the dielectric `permittivity` of bulk value `bulk`, given
/// the periodic electrostatic solvation energy `periodic` of the same
/// charge and medium.
///
/// # Errors
/// Propagates the grid's errors.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "one self-consistent solve with its moments and energies"
)]
pub fn correction(
    ops: &impl FieldOps,
    frame: &Frame,
    charge: &[f64],
    permittivity: &[f64],
    bulk: f64,
    periodic: f64,
    tolerance: f64,
    max_iterations: u32,
) -> Result<Correction> {
    let n = ops.len();
    let element = ops.element();
    let volume = element * n as f64;
    let side = frame.side;
    let four_pi = 4.0 * std::f64::consts::PI;
    let quadratic = 2.0 * std::f64::consts::PI / (3.0 * side * side * side);
    let madelung = CUBIC_MADELUNG / side;
    let d = &frame.displacement;
    let moments = |field: &[f64]| -> (f64, [f64; 3], f64) {
        let q = element * reduce::sum(field);
        let dipole: [f64; 3] = std::array::from_fn(|a| {
            let v: Vec<f64> = field.iter().zip(d).map(|(f, r)| f * r[a]).collect();
            element * reduce::sum(&v)
        });
        let v: Vec<f64> = field
            .iter()
            .zip(d)
            .map(|(f, r)| f * ((r[0] * r[0] + r[1] * r[1]) + r[2] * r[2]))
            .collect();
        (q, dipole, element * reduce::sum(&v))
    };
    let (q, ds, qs) = moments(charge);
    let qt = q / bulk;
    // ½∫ρ Δ for the moments (q', d', Q') of the countercharge potential.
    let half_pcc = |qp: f64, dp: [f64; 3], qq: f64| -> f64 {
        let dot = (ds[0] * dp[0] + ds[1] * dp[1]) + ds[2] * dp[2];
        0.5 * (madelung * qp * q - quadratic * ((qp * qs + qq * q) - 2.0 * dot))
    };
    // The periodic vacuum potential of the mean-free charge.
    let mean = q / volume;
    let neutral: Vec<f64> = charge.iter().map(|c| four_pi * (c - mean)).collect();
    let vacuum = ops.inverse_laplacian(&neutral, 0.0)?;
    let vacuum_gradient = ops.gradient(&vacuum)?;
    let flux: [Vec<f64>; 3] = std::array::from_fn(|axis| {
        vacuum_gradient[axis]
            .iter()
            .zip(permittivity)
            .map(|(g, e)| g * (e - 1.0))
            .collect()
    });
    // Fixed part of the source: ∇·((ε − 1)∇φ₀) + 4π(q − q_t ε)/Ω.
    let mut fixed = ops.divergence(&flux)?;
    for (f, e) in fixed.iter_mut().zip(permittivity) {
        *f += four_pi * (q - qt * e) / volume;
    }
    let slope = ops.gradient(permittivity)?;
    let medium = Medium {
        permittivity,
        screening: None,
    };
    let mut dipole: [f64; 3] = ds.map(|x| x / bulk);
    let mut psi: Option<Vec<f64>> = None;
    let mut iterations = 0;
    let mut error = 0.0;
    let mut lost = 0.0;
    let mut second = qs / bulk;
    for _ in 0..MAX_DIPOLE_CYCLES {
        // ∇ε·∇Δ with ∇Δ = −(4π/3L³)(q_t r − d_t) = −2 quadratic (q_t r − d_t).
        let mut rhs: Vec<f64> = (0..n)
            .map(|j| {
                let g: [f64; 3] =
                    std::array::from_fn(|a| -2.0 * quadratic * (qt * d[j][a] - dipole[a]));
                fixed[j] + (slope[0][j] * g[0] + slope[1][j] * g[1]) + slope[2][j] * g[2]
            })
            .collect();
        let offset = reduce::sum(&rhs) / n as f64;
        lost = offset * volume / four_pi;
        for x in &mut rhs {
            *x -= offset;
        }
        let solved = conjugate_gradients(
            ops,
            &medium,
            &rhs,
            psi.as_deref(),
            tolerance,
            max_iterations,
        )?;
        iterations += solved.iterations;
        error = solved.error;
        // The total charge: ρ − q/Ω + (−∇²ψ)/4π + q_t/Ω on the cell.
        let laplacian = ops.divergence(&solved.gradient)?;
        let total: Vec<f64> = (0..n)
            .map(|j| charge[j] - mean - laplacian[j] / four_pi + qt / volume)
            .collect();
        let (_, next, q2) = moments(&total);
        second = q2;
        let moved = (0..3)
            .map(|a| (next[a] - dipole[a]).abs())
            .fold(0.0, f64::max);
        dipole = next;
        psi = Some(solved.x);
        if moved < DIPOLE_TOLERANCE {
            break;
        }
    }
    let psi = psi.unwrap_or_else(|| vec![0.0; n]);
    let isolated = 0.5 * element * reduce::dot(charge, &psi) + half_pcc(qt, dipole, second)
        - half_pcc(q, ds, qs);
    Ok(Correction {
        energy: isolated - periodic,
        monopole: 0.5 * madelung * q * q * (1.0 / bulk - 1.0),
        isolated,
        lost_charge: lost,
        dipole,
        iterations,
        error,
    })
}
