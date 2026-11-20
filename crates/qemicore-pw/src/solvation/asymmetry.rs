//! A charge-asymmetric dielectric: the SCCS thresholds shifted by the
//! outward electric field of the solute, after the cavity of the CANDLE
//! model (Sundararaman and Goddard 2015, eqs. 5–6).
//!
//! # Why
//!
//! A cavity read from the electron density alone solvates cations too
//! strongly and anions too weakly: the density-based models fitted to
//! neutral molecules miss anions by more than 15 kcal/mol, and the SCCS
//! anion fit of Dupont, Andreussi and Marzari (2013) needs thresholds about
//! an order of magnitude above the neutral ones. CANDLE replaces separate
//! parameter sets by a dependence of the cavity on the solute's own field:
//! where the field points out of the solute (an anion-like region, in the
//! sign convention below) the critical density is raised and the cavity
//! shrinks.
//!
//! # The shift
//!
//! With `n̄ = w * n` and `φ̄ = K w * (ρ_ion − n)` the density and the
//! electrostatic potential of the solute charge smoothed by the normalised
//! Gaussian `w` of width `a`, `ê = ∇n̄/|∇n̄|` the inward normal of the cavity
//! and `p` the sensitivity, CANDLE's argument `|p| ê·∇K̂ρ̄_el` (electrons
//! positive) is here `x = −|p| ê·∇φ̄` (ions positive): negative where the
//! field points inward (cation-like), positive where it points outward
//! (anion-like). The shift of the log-thresholds is
//!
//! `t = sign(p) f_sat(x)`, `f_sat(x) = D_max tanh(x²)` for `x > 0`, `0` otherwise,
//!
//! so that `ρ_min` and `ρ_max` become `ρ_min e^t`, `ρ_max e^t`: the dielectric
//! reads the switch at `n e^{−t}`. CANDLE's `D_max = 3` bounds the shift to a
//! factor of `e³ ≈ 20`, "just sufficient to cover the parameter changes
//! observed in the SCCS fits", and the smoothing is what makes the
//! field-dependence stable ("a similar dependence on the solute electric
//! field would be extremely unstable in a conventional isodensity model").
//!
//! # What is adopted and what is not
//!
//! Only the threshold shift is taken from CANDLE; its cavity (all-electron
//! density convolved with a model solvent density), its weighted-density
//! cavitation energy and its dispersion term are not, so CANDLE's fitted
//! `p_cav = 36.5 e a₀/E_h` belongs to a different model. Here the shift acts
//! on the SCCS permittivity alone: the quantum surface and volume and the
//! electrolyte switch keep the unshifted cavity. `a` defaults to 1.0 Bohr,
//! the width of CANDLE's Gaussian water density (its eq. 4 with
//! `Z_val = 8`, `R_vdW = 1.385 Å` and `n̄_c = 1.42×10⁻³`).
//!
//! # Derivatives
//!
//! The energy depends on `t` through `ε(n e^{−t})`, so `∂E/∂t = −n ∂E/∂n|_ε`
//! pointwise; [`backward`] turns `g_t = ∂E/∂t` into the density and ionic
//! potentials by the chain rule through `ê` (a regularised unit vector,
//! `u/√(|u|² + η²)`) and through `φ̄`, all with spectral operators, so the
//! Kohn–Sham potential and the forces are exact derivatives of the grid
//! energy.

use qemicore_common::Result;

use super::poisson::FieldOps;

/// Regularisation `η` of the cavity normal where the smoothed density is
/// flat, in electrons per Bohr⁴: far below the gradient anywhere in the
/// switching window of a solute.
pub const NORMAL_FLOOR: f64 = 1e-10;

/// The field-dependent threshold shift of one density.
#[derive(Debug, Clone)]
pub struct Shift {
    /// `t(r)`, the shift of the log-thresholds.
    pub value: Vec<f64>,
    /// `dt/dx`.
    slope: Vec<f64>,
    /// `u = ∇n̄`.
    normal: [Vec<f64>; 3],
    /// `F = ∇φ̄`.
    field: [Vec<f64>; 3],
}

/// `f_sat(x)` and its derivative.
fn saturation(x: f64, limit: f64) -> (f64, f64) {
    if x <= 0.0 {
        return (0.0, 0.0);
    }
    let t = (x * x).tanh();
    (limit * t, limit * 2.0 * x * (1.0 - t * t))
}

/// The shift for the valence density `density` and the ionic charge `ions`
/// (positive), with sensitivity `sensitivity` (`p`, e·Bohr/Hartree), bound
/// `limit` (`D_max`) and smoothing width `width` (Bohr).
///
/// # Errors
/// Propagates the grid's errors.
pub fn shift(
    ops: &impl FieldOps,
    density: &[f64],
    ions: &[f64],
    sensitivity: f64,
    limit: f64,
    width: f64,
) -> Result<Shift> {
    let four_pi = 4.0 * std::f64::consts::PI;
    let smoothed = ops.smooth(density, width)?;
    let normal = ops.gradient(&smoothed)?;
    let charge: Vec<f64> = ions
        .iter()
        .zip(density)
        .map(|(i, n)| four_pi * (i - n))
        .collect();
    let potential = ops.inverse_laplacian(&ops.smooth(&charge, width)?, 0.0)?;
    let field = ops.gradient(&potential)?;
    let p = sensitivity.abs();
    let sign = sensitivity.signum();
    let n = density.len();
    let mut value = Vec::with_capacity(n);
    let mut slope = Vec::with_capacity(n);
    for j in 0..n {
        let u = [normal[0][j], normal[1][j], normal[2][j]];
        let m = ((u[0] * u[0] + u[1] * u[1]) + u[2] * u[2] + NORMAL_FLOOR * NORMAL_FLOOR).sqrt();
        let along = (u[0] * field[0][j] + u[1] * field[1][j]) + u[2] * field[2][j];
        let x = -p * along / m;
        let (f, df) = saturation(x, limit);
        value.push(sign * f);
        slope.push(sign * df);
    }
    Ok(Shift {
        value,
        slope,
        normal,
        field,
    })
}

/// The potentials of `∫g_t t`: `(∂/∂n, ∂/∂ρ_ion)` for `weight` `= g_t =
/// ∂E/∂t`, with the same `sensitivity` and `width` as the [`shift`].
///
/// With `x = −|p| (u·F)/m`, `m = √(|u|² + η²)`, `u = ∇(w * n)` and
/// `F = ∇K w * (ρ_ion − n)`:
/// `∂E/∂n = |p| w * ∇·[g_x (F/m − u(u·F)/m³)] − χ`, `∂E/∂ρ_ion = χ`,
/// `χ = |p| w * K ∇·(g_x u/m)`, `g_x = g_t dt/dx`.
///
/// # Errors
/// Propagates the grid's errors.
pub fn backward(
    ops: &impl FieldOps,
    shift: &Shift,
    weight: &[f64],
    sensitivity: f64,
    width: f64,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let four_pi = 4.0 * std::f64::consts::PI;
    let p = sensitivity.abs();
    let n = weight.len();
    let mut through_normal: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::with_capacity(n));
    let mut through_field: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::with_capacity(n));
    for (j, w) in weight.iter().enumerate() {
        let gx = w * shift.slope[j];
        let u = [shift.normal[0][j], shift.normal[1][j], shift.normal[2][j]];
        let f = [shift.field[0][j], shift.field[1][j], shift.field[2][j]];
        let m2 = (u[0] * u[0] + u[1] * u[1]) + u[2] * u[2] + NORMAL_FLOOR * NORMAL_FLOOR;
        let m = m2.sqrt();
        let along = (u[0] * f[0] + u[1] * f[1]) + u[2] * f[2];
        for a in 0..3 {
            through_normal[a].push(gx * (f[a] / m - u[a] * along / (m2 * m)));
            through_field[a].push(gx * u[a] / m);
        }
    }
    let first = ops.smooth(&ops.divergence(&through_normal)?, width)?;
    let divergence: Vec<f64> = ops
        .divergence(&through_field)?
        .iter()
        .map(|x| four_pi * x)
        .collect();
    let chi: Vec<f64> = ops
        .smooth(&ops.inverse_laplacian(&divergence, 0.0)?, width)?
        .iter()
        .map(|x| p * x)
        .collect();
    let density: Vec<f64> = first.iter().zip(&chi).map(|(a, c)| p * a - c).collect();
    Ok((density, chi))
}

/// Width of CANDLE's Gaussian solvent density from its eq. 4,
/// `Z²/(2σ√π)³ exp(−R²/σ²) = n̄_c`, solved for `σ` (Bohr) by bisection on the
/// branch above the maximum of the left side.
#[must_use]
pub fn candle_width(valence: f64, radius: f64, critical: f64) -> f64 {
    let f = |s: f64| {
        valence * valence / (2.0 * s * std::f64::consts::PI.sqrt()).powi(3)
            * (-(radius * radius) / (s * s)).exp()
            - critical
    };
    // The left side peaks at σ² = 2R²/3 and falls on both sides; the
    // physical root is the smaller σ, below the peak.
    let (mut lo, mut hi) = (0.05 * radius, (2.0 / 3.0_f64).sqrt() * radius);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if f(mid) > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}
