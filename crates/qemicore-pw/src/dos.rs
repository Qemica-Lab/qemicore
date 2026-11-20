//! Density of states by Gaussian broadening.
//!
//! Each level `ε` with weight `w` (k weight × spin degeneracy) contributes
//! `w exp(−((E − ε)/σ)²)/(σ√π)` to the density of states and its exact
//! integral `w ½ erfc((ε − E)/σ)` to the integrated density of states, so the
//! two are consistent by construction and the integrated curve tends to the
//! number of states. `σ` here is a plotting width, independent of any smearing
//! used in the self-consistent run. The tetrahedron method is not implemented.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::special::erfc;

use crate::basis::{invalid, unsupported};

/// Largest number of energy samples.
pub const MAX_POINTS: usize = 1 << 20;

/// A broadened density of states on a uniform energy grid.
#[derive(Debug, Clone, PartialEq)]
pub struct Dos {
    /// Energies in Hartree.
    pub energies: Vec<f64>,
    /// States per Hartree per cell, `[spin][energy]`.
    pub density: Vec<Vec<f64>>,
    /// Integrated number of states below each energy, `[spin][energy]`.
    pub integrated: Vec<Vec<f64>>,
}

/// Broaden `eigenvalues[k][spin][band]` (Hartree) with k weights `weights`.
/// An unpolarised run has one spin channel, counted twice.
///
/// # Errors
/// Refuses mismatched or empty inputs, a nonpositive width, an empty or
/// reversed window, fewer than two or more than [`MAX_POINTS`] samples, memory
/// exhaustion and cancellation.
pub fn run(
    ctx: &Ctx,
    eigenvalues: &[Vec<Vec<f64>>],
    weights: &[f64],
    width: f64,
    window: (f64, f64),
    points: usize,
) -> Result<Dos> {
    ctx.check_cancelled()?;
    let spins = eigenvalues.first().map_or(0, Vec::len);
    if eigenvalues.is_empty()
        || eigenvalues.len() != weights.len()
        || !(1..=2).contains(&spins)
        || eigenvalues.iter().any(|k| k.len() != spins)
        || weights.iter().any(|w| !(*w > 0.0 && w.is_finite()))
        || eigenvalues
            .iter()
            .flatten()
            .flatten()
            .any(|e| !e.is_finite())
    {
        return Err(invalid(
            "pw.dos",
            "need finite levels for one or two spin channels at every k point and one positive weight per k point",
        ));
    }
    let sampled = width > 0.0
        && width.is_finite()
        && window.0.is_finite()
        && window.1.is_finite()
        && window.1 > window.0
        && points >= 2;
    if !sampled {
        return Err(invalid(
            "pw.dos",
            "need a positive width, an increasing finite window and at least two samples",
        ));
    }
    if points > MAX_POINTS {
        return Err(unsupported(
            format!("a density of states on {points} samples"),
            "the energy grid stops at 2^20 samples",
        ));
    }
    ctx.memory()
        .check(points as u64 * 8 * (1 + 2 * spins as u64))?;
    let degeneracy = if spins == 1 { 2.0 } else { 1.0 };
    let step = (window.1 - window.0) / (points - 1) as f64;
    let energies: Vec<f64> = (0..points).map(|i| window.0 + step * i as f64).collect();
    let normalisation = 1.0 / (width * std::f64::consts::PI.sqrt());
    let mut density = vec![vec![0.0; points]; spins];
    let mut integrated = vec![vec![0.0; points]; spins];
    for (levels, &weight) in eigenvalues.iter().zip(weights) {
        ctx.check_cancelled()?;
        for (spin, channel) in levels.iter().enumerate() {
            for &level in channel {
                for (i, &energy) in energies.iter().enumerate() {
                    let x = (energy - level) / width;
                    density[spin][i] += weight * degeneracy * normalisation * (-x * x).exp();
                    integrated[spin][i] += weight * degeneracy * 0.5 * erfc(-x);
                }
            }
        }
    }
    Ok(Dos {
        energies,
        density,
        integrated,
    })
}
