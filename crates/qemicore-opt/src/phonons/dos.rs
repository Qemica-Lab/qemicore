//! The phonon density of states, by Gaussian broadening of a mesh.
//!
//! ```text
//! g(E) = (1/N_q) Σ_qν  exp(−(E − ħω_qν)² / 2σ²) / (σ √2π)
//! ```
//!
//! per primitive cell, so that `∫ g dE = 3 N_prim`. The width `σ` is the
//! caller's and has no default: it is a smoothing of a finite mesh, not a
//! property of the crystal, and the density is only meaningful once it no
//! longer changes when the mesh is refined at fixed `σ`.
//!
//! The grid is chosen here so that the integral is not at the mercy of it. It
//! runs [`CUTOFF_WIDTHS`] widths beyond the lowest and the highest frequency,
//! with [`POINTS_PER_WIDTH`] points per width, and every Gaussian is summed
//! out to the same number of widths. The broadening puts weight at negative
//! energy next to the acoustic modes at Γ, and imaginary modes sit there in
//! their own right; both are on the grid, and
//! [`DensityOfStates::negative_weight`] says how much.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::workspace::Reservation;

use super::mesh::Mesh;

/// Grid points per broadening width. The trapezoid rule on a Gaussian sampled
/// this finely is exact to `exp(−2π² · 16)`, far below round-off.
pub const POINTS_PER_WIDTH: usize = 4;
/// Widths out to which each Gaussian is summed and the grid extends; the
/// weight beyond is `erfc(8/√2) ≈ 1.2e-15`.
pub const CUTOFF_WIDTHS: usize = 8;
/// Largest number of grid points; a narrower width relative to the bandwidth
/// is refused.
pub const MAX_POINTS: usize = 1_000_000;

/// A broadened density of states per primitive cell.
#[derive(Debug, Clone, PartialEq)]
pub struct DensityOfStates {
    /// Grid of `ħω`, Hartree, uniform and ascending.
    pub energies: Vec<f64>,
    /// States per Hartree per primitive cell at each grid point.
    pub density: Vec<f64>,
    /// Gaussian width `σ`, Hartree.
    pub width: f64,
    /// Grid spacing, Hartree.
    pub spacing: f64,
    /// `∫ g dE` by the trapezoid rule over the grid; `3 N_prim`.
    pub integral: f64,
    /// The part of that integral at negative energy: broadening of the modes
    /// near zero, and imaginary modes.
    pub negative_weight: f64,
    /// Modes per primitive cell, `3 N_prim`.
    pub modes: usize,
    /// What this density does not contain.
    pub omitted: Vec<String>,
}

/// Broaden the frequencies of a mesh with Gaussians of width `width` Hartree.
///
/// # Errors
/// [`QError::InvalidInput`] for a width that is not positive and finite, or
/// so narrow that the grid would exceed [`MAX_POINTS`];
/// [`QError::MemoryExceeded`]; [`QError::Cancelled`].
pub fn broaden(ctx: &Ctx, mesh: &Mesh, width: f64) -> Result<DensityOfStates> {
    ctx.check_cancelled()?;
    let invalid = |message: String| QError::InvalidInput {
        field: "phonons.broadening".into(),
        message,
    };
    if !(width.is_finite() && width > 0.0) {
        return Err(invalid(format!(
            "expected a positive finite width in Hartree, got {width}"
        )));
    }
    let spacing = width / POINTS_PER_WIDTH as f64;
    let reach = CUTOFF_WIDTHS * POINTS_PER_WIDTH;
    let margin = CUTOFF_WIDTHS as f64 * width;
    let (lowest, highest) = (mesh.lowest(), mesh.highest());
    let span = (highest - lowest + 2.0 * margin) / spacing;
    if !(span.is_finite() && span < MAX_POINTS as f64 - 2.0) {
        return Err(invalid(format!(
            "a width of {width:e} Hartree needs more than {MAX_POINTS} grid points to cover the \
             band from {lowest:e} to {highest:e} Hartree"
        )));
    }
    // Bounded by the check above, and non-negative.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let count = span.ceil() as usize + 2;
    let _workspace = Reservation::new(ctx, 16 * count as u64)?;
    let origin = lowest - margin - spacing;
    let energies: Vec<f64> = (0..count).map(|i| origin + i as f64 * spacing).collect();

    let weight = 1.0 / (mesh.points.len() as f64 * width * std::f64::consts::TAU.sqrt());
    let mut density = vec![0.0; count];
    for (index, frequency) in mesh.frequencies().iter().enumerate() {
        if index % 4096 == 0 {
            ctx.check_cancelled()?;
        }
        // The grid point nearest the mode; within the grid by construction.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let centre = ((frequency - origin) / spacing).round() as usize;
        let first = centre.saturating_sub(reach);
        let last = (centre + reach).min(count - 1);
        for point in first..=last {
            let x = (energies[point] - frequency) / width;
            density[point] += weight * (-0.5 * x * x).exp();
        }
    }

    let mut integral = 0.0;
    let mut negative_weight = 0.0;
    for (energy, value) in energies.iter().zip(&density) {
        integral += value * spacing;
        if *energy < 0.0 {
            negative_weight += value * spacing;
        }
    }
    Ok(DensityOfStates {
        energies,
        density,
        width,
        spacing,
        integral,
        negative_weight,
        modes: mesh.modes,
        omitted: super::omitted(),
    })
}
