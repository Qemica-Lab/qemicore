//! Explicit, bounded recovery when reported energies cannot resolve a descent.
//!
//! This is an original native acceptance policy, not a callback-error bound or
//! a physical accuracy certificate. Strict optimizer and ordinary-job defaults
//! are unchanged. Recovery requires both a small predicted descent and fresh
//! reduction of both projected Cartesian force measures. Convergence thresholds
//! are never relaxed. Observed energies need not be monotone on this path.

use super::{Coordinates, MAX_CYCLES, Optimized, invalid, numeric, rfo};
use qemicore_common::{Result, ctx::Ctx, units::Energy};
use qemicore_mol::Molecule;

/// Caller-declared controls; deliberately no implicit default.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Maximum observed uphill change and magnitude of unresolved model descent.
    pub energy_tolerance: Energy,
    /// Each fresh projected force measure must be at most this fraction of its
    /// previous value. Strictly between zero and one.
    pub force_ratio: f64,
    /// Maximum uphill acceptances, at most the requested optimization cycles.
    pub maximum_steps: usize,
}

impl Settings {
    /// Validate the explicit policy against the optimization cycle limit.
    ///
    /// # Errors
    /// Nonfinite/nonpositive energy window, invalid ratio, zero/excess count,
    /// or a cumulative energy allowance that cannot be represented finitely.
    pub fn validate(self, max_cycles: usize) -> Result<()> {
        let tolerance = self.energy_tolerance.as_hartree();
        if !tolerance.is_finite()
            || tolerance <= 0.
            || !self.force_ratio.is_finite()
            || self.force_ratio <= 0.
            || self.force_ratio >= 1.
            || self.maximum_steps == 0
            || self.maximum_steps > MAX_CYCLES
            || self.maximum_steps > max_cycles
            || !(tolerance * f64::from(u32::try_from(self.maximum_steps).unwrap_or(u32::MAX)))
                .is_finite()
        {
            return Err(invalid(
                "invalid internal optimizer energy-resolution policy",
            ));
        }
        Ok(())
    }
}

/// Policy and observed recovery history. These are numerical diagnostics, not
/// an estimate of the unknown error of the callback or the final geometry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Evidence {
    /// Explicit policy selected by the caller.
    pub settings: Settings,
    /// Accepted positive-energy steps only; ordinary downhill steps do not count.
    pub steps: usize,
    /// Sum of positive observed changes in accepted cycles.
    pub cumulative_energy_increase: Energy,
    /// Largest positive observed change in an accepted cycle, or zero.
    pub maximum_energy_increase: Energy,
}

impl Evidence {
    pub(super) fn new(settings: Settings) -> Self {
        Self {
            settings,
            steps: 0,
            cumulative_energy_increase: Energy::hartree(0.),
            maximum_energy_increase: Energy::hartree(0.),
        }
    }

    pub(super) fn accepts_energy(self, change: f64) -> bool {
        self.steps < self.settings.maximum_steps
            && change.is_finite()
            && change > 0.
            && change <= self.settings.energy_tolerance.as_hartree()
    }

    pub(super) fn admits(self, change: f64, predicted: f64, old: &[f64], new: &[f64]) -> bool {
        if !self.accepts_energy(change)
            || !predicted.is_finite()
            || predicted >= 0.
            || predicted < -self.settings.energy_tolerance.as_hartree()
            || old.is_empty()
            || old.len() != new.len()
            || !old.iter().chain(new).all(|v| v.is_finite())
        {
            return false;
        }
        let old_max = rfo::max_abs(old);
        let old_rms = rfo::rms(old);
        old_max > 0.
            && old_rms > 0.
            && old_rms.is_finite()
            && rfo::max_abs(new) <= self.settings.force_ratio * old_max
            && rfo::rms(new) <= self.settings.force_ratio * old_rms
    }

    pub(super) fn record(&mut self, change: f64) -> Result<()> {
        let cumulative = self.cumulative_energy_increase.as_hartree() + change;
        if !self.accepts_energy(change) || !cumulative.is_finite() {
            return Err(numeric("invalid internal optimizer resolution evidence"));
        }
        self.steps += 1;
        self.cumulative_energy_increase = Energy::hartree(cumulative);
        self.maximum_energy_increase =
            Energy::hartree(self.maximum_energy_increase.as_hartree().max(change));
        Ok(())
    }
}

/// Minimize in a fixed chart with explicit numerical-resolution recovery.
/// Empty constraints select the unconstrained path. Held targets, callback
/// validation, trust limits, memory admission and all four convergence criteria
/// are identical to the strict driver. Resetting charts is not supported here.
///
/// # Errors
/// As [`super::run_constrained`], plus invalid resolution settings. Exhausted
/// recovery counts do not force acceptance or imply convergence.
pub fn run<'a, F>(
    ctx: &'a Ctx,
    start: &Molecule,
    coordinates: &Coordinates,
    optimization: rfo::Settings,
    constraints: &crate::Constraints,
    settings: Settings,
    energy_gradient: F,
) -> Result<Optimized<'a>>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    super::run_impl(
        ctx,
        start,
        coordinates,
        optimization,
        (!constraints.is_empty()).then_some(constraints),
        Some(settings),
        energy_gradient,
    )
}

#[cfg(test)]
mod tests;
