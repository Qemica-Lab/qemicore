//! The transmission coefficient's uncertainty carried into a rate.
//!
//! [`super::tst`] carries the barrier's interval through the exponential with
//! `κ` held fixed. But `κ` depends on numbers that carry error of their own:
//! Wigner's on the saddle's imaginary wavenumber, Eckart's on it and on the
//! zero-point-corrected forward and reverse barriers `V₁` and `V₂` — the very
//! energies whose sources already widen the rate. This module carries both.
//!
//! # One energy, every source on it
//!
//! Writing `κ` into the exponent,
//!
//! ```text
//! G_eff = ΔG‡ − k_BT ln κ(ν‡, V₁, V₂),     k = σ (k_BT/h) (c°)^{1−m} exp(−G_eff/k_BT)
//! ```
//!
//! puts `κ`'s uncertainty on the energy scale of the rest of the budget, and
//! the rate is the Boltzmann map of `G_eff` by its endpoints
//! ([`qemicore_uq::propagate::monotone::boltzmann`]). Each error source becomes
//! one source on `G_eff`, under its own identity, whose deviations at its two
//! extremes are evaluated exactly — by re-evaluating the correction, never by a
//! derivative — so `κ`'s asymmetry is kept:
//!
//! - a source on a species' free energy moves `ΔG‡` by `d` (saddle minus
//!   reactants). Read as an error in the electronic energy, it moves the
//!   zero-point levels by the same amount, so `V₁` moves by `d` and `V₂` by
//!   `e` (saddle minus products). Its deviation on `G_eff` is
//!   `d − k_BT ln[κ(ν‡, V₁ + d, V₂ + e)/κ]`. A source on a product alone has
//!   `d = 0` and reaches the rate only through `κ`;
//! - a source on the imaginary wavenumber, in cm⁻¹, has the deviation
//!   `−k_BT ln[κ(ν‡ + δ)/κ]` at fixed barriers.
//!
//! The first kind is Eckart's alone: Wigner's `κ` does not see the barrier.
//! The forward and reverse barriers' own intervals are reported as propagated
//! quantities, from the same sources on the same species.
//!
//! # The extremes are at the ends, checked
//!
//! A source's deviations at its two extremes are its reach on `G_eff` only if
//! `G_eff` is monotone along it. Along a source on the saddle, `ΔG‡`, `V₁` and
//! `V₂` rise together: the exponential falls and `κ` grows, and nothing in the
//! fitted Eckart form guarantees which wins everywhere. So each source is
//! probed: `G_eff` is evaluated at [`PROBES_PER_SIDE`] evenly spaced points on
//! each side of the centre, and every consecutive pair must be ordered as the
//! two ends are, to within [`MONOTONE_SLACK`] thermal energies — the
//! resolution of the thermal average, below which an apparent reversal is
//! quadrature noise and not evidence. A source along which `G_eff` turns is
//! refused, because its endpoint deviations would understate its reach. As in
//! [`qemicore_uq::propagate::monotone`], a probe is evidence, not proof; the
//! tests check the same property on a grid five times finer.
//!
//! # What is not represented
//!
//! Each source's effect on `G_eff` is exact, `κ`'s nonlinearity in it
//! included. Distinct sources are then composed by the budget's own rule, as
//! everywhere in this layer, and that rule treats their effects as additive.
//! `κ` is not additive: moving two sources at once changes it by other than
//! the sum of their separate changes. That interaction, second order in the
//! deviations, is not represented. Reading a free-energy source as an
//! electronic-energy error is an assumption: every error kind this engine
//! records is one of the electronic structure, but a source a caller placed on
//! the thermal correction alone would move `V₁` and `V₂` where it should not.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_uq::propagate::{Propagated, Quantity, Source, linear, monotone};

use super::tst::{self, Rate};
use super::tunnelling::{self, Model};
use super::{State, invalid, kt};

/// Points at which `G_eff` is evaluated on each side of the centre of a
/// source, to check that its extremes are at its ends.
pub const PROBES_PER_SIDE: usize = 4;

/// The largest reversal of `G_eff` between neighbouring probes that is read
/// as quadrature noise rather than a turning point, in thermal energies.
pub const MONOTONE_SLACK: f64 = 1e-11;

/// A rate and the error sources on the saddle's imaginary wavenumber.
#[derive(Debug, Clone, Copy)]
pub struct Input<'a> {
    /// The rate, exactly as [`tst::run`] takes it. Its records' error sources
    /// are the barrier sources carried into `κ`.
    pub rate: tst::Input<'a>,
    /// Error sources on the imaginary wavenumber, in cm⁻¹: the wavenumber at
    /// a source's upper extreme is `ν‡ + at_upper` and at its lower
    /// `ν‡ + at_lower`. Both must stay negative. Ignored without a tunnelling
    /// correction, which has no `κ` to move.
    pub wavenumber_sources: &'a [Source],
}

/// What was carried into `κ`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Carried {
    /// No tunnelling correction: `κ = 1` exactly and nothing moves it.
    NoCorrection,
    /// Wigner: the wavenumber's sources. `κ` does not depend on the barrier.
    Wigner {
        /// Sources on the imaginary wavenumber.
        wavenumber_sources: usize,
    },
    /// Eckart: the wavenumber's sources and every source on a record that
    /// fixes `V₁` or `V₂`.
    Eckart {
        /// Sources on the imaginary wavenumber.
        wavenumber_sources: usize,
        /// Distinct sources on the reactants, the saddle and the products.
        barrier_sources: usize,
    },
}

impl Carried {
    /// What was carried, in words, for a result to state.
    #[must_use]
    pub fn statement(&self) -> String {
        match *self {
            Self::NoCorrection => {
                "no tunnelling correction: κ = 1 exactly, and the interval is the barrier's".into()
            }
            Self::Wigner { wavenumber_sources } => format!(
                "carried: {wavenumber_sources} error source(s) on the saddle's imaginary \
                 wavenumber, each re-evaluated through Wigner's κ at its two extremes as a source \
                 on ΔG‡ − k_BT ln κ; Wigner's κ does not depend on the barrier height"
            ),
            Self::Eckart {
                wavenumber_sources,
                barrier_sources,
            } => format!(
                "carried: {wavenumber_sources} error source(s) on the saddle's imaginary \
                 wavenumber and {barrier_sources} on the records that fix the forward and reverse \
                 barriers, each re-evaluated through the Eckart κ at its two extremes as a source \
                 on ΔG‡ − k_BT ln κ; distinct sources are composed by the budget's rule, which \
                 does not represent their interaction inside κ"
            ),
        }
    }
}

/// How one source on the records moved the Eckart barrier and `κ`.
#[derive(Debug, Clone, PartialEq)]
pub struct BarrierShift {
    /// The source's identity.
    pub id: String,
    /// Signed change of `V₁` at the source's upper and lower extremes, Hartree.
    pub forward: (f64, f64),
    /// Signed change of `V₂` at the same two extremes, Hartree.
    pub reverse: (f64, f64),
    /// `κ` at the same two extremes.
    pub kappa: (f64, f64),
}

/// A rate constant whose interval includes the transmission coefficient's.
#[derive(Debug, Clone, PartialEq)]
pub struct Transmitted {
    /// The rate as [`tst::run`] computes it, `κ` held fixed in its interval.
    pub rate: Rate,
    /// `ΔG‡ − k_BT ln κ`, Hartree, linear route, with every source carried:
    /// the energy a rate target resolves to.
    pub effective_barrier: Propagated,
    /// The rate constant with `κ`'s interval included. Its value is
    /// [`Rate::constant`]'s to rounding.
    pub constant: Propagated,
    /// `κ` with its own interval and dominant-term report.
    pub kappa: Propagated,
    /// `V₁`, the zero-point-corrected barrier from the reactants, Hartree,
    /// with its interval. Its value is [`Rate::forward_barrier`] to the bit.
    pub forward_barrier: Propagated,
    /// `V₂`, from the products, when they were given.
    pub reverse_barrier: Option<Propagated>,
    /// For Eckart, one entry per source on the records, in the order of
    /// first appearance on `ΔG‡` and then on `V₂`.
    pub barrier_shifts: Vec<BarrierShift>,
    /// What was carried.
    pub carried: Carried,
}

/// The rate of `input.rate` with the transmission coefficient's dependence on
/// the imaginary wavenumber and, for Eckart, on the barrier heights carried
/// into its interval.
///
/// # Errors
/// Everything [`tst::run`] returns; [`QError::InvalidInput`] naming the source
/// for a wavenumber source that is not finite or reaches a real wavenumber, a
/// record source whose extreme leaves no barrier on one side, a source along
/// which `G_eff` is not monotone, or two sources under one identity;
/// [`QError::Numeric`] when the rate underflows; the tunnelling correction's
/// own refusals at a source's extreme; and cancellation.
pub fn run(ctx: &Ctx, input: &Input<'_>) -> Result<Transmitted> {
    ctx.check_cancelled()?;
    let rate = tst::run(ctx, &input.rate)?;
    let combination = input.rate.combination;
    let thermal = kt(rate.temperature);

    let mut forward_barrier = zero_point_change(
        ctx,
        "V₁",
        input.rate.saddle,
        input.rate.reactants,
        combination,
    )?;
    // The same number the rate reports, to the bit; the deviations are the
    // linear combination's.
    forward_barrier.value = rate.forward_barrier;
    let reverse_barrier = match (input.rate.products, rate.reverse_barrier) {
        (Some(products), Some(value)) => {
            let mut reverse =
                zero_point_change(ctx, "V₂", input.rate.saddle, products, combination)?;
            reverse.value = value;
            Some(reverse)
        }
        _ => None,
    };

    let model = rate.tunnelling.model;
    let kappa0 = rate.tunnelling.kappa;
    let probe = Probe {
        ctx,
        model,
        temperature: rate.temperature,
        thermal,
        kappa0,
    };
    let (carried, mut sources, barrier_shifts, omitted) = match model {
        Model::None => (Carried::NoCorrection, Vec::new(), Vec::new(), Vec::new()),
        Model::Wigner { .. } => (
            Carried::Wigner {
                wavenumber_sources: input.wavenumber_sources.len(),
            },
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ),
        Model::Eckart { .. } => {
            let reverse = reverse_barrier.as_ref().ok_or_else(|| QError::Internal {
                location: "answers::transmission".into(),
                message: "an Eckart rate was returned without its reverse barrier".into(),
            })?;
            let (sources, shifts) =
                probe.barrier_sources(&rate.free_energy_of_activation, reverse)?;
            (
                Carried::Eckart {
                    wavenumber_sources: input.wavenumber_sources.len(),
                    barrier_sources: shifts.len(),
                },
                sources,
                shifts,
                reverse.omitted.clone(),
            )
        }
    };
    if !matches!(model, Model::None) {
        let mut wavenumber = probe.wavenumber_sources(input.wavenumber_sources)?;
        wavenumber.append(&mut sources);
        sources = wavenumber;
    }

    let barrier = rate.free_energy_of_activation.as_quantity()?;
    let shift = Quantity {
        label: "−k_BT ln κ".into(),
        value: -thermal * kappa0.ln(),
        sources,
        omitted,
    };
    let effective_barrier = linear::run(
        ctx,
        "ΔG‡ − k_BT ln κ",
        &[(1.0, &barrier), (1.0, &shift)],
        0.0,
        combination,
    )?;
    let prefactor = rate.path_degeneracy * rate.frequency_factor * rate.standard_state_factor;
    let constant = monotone::boltzmann(ctx, "k", &effective_barrier, thermal, prefactor)?;
    if constant.value <= 0.0 {
        return Err(QError::Numeric {
            operation: "answers.transmission".into(),
            message: format!(
                "the rate constant underflowed: (ΔG‡ − kT ln κ)/kT = {}",
                effective_barrier.value / thermal
            ),
        });
    }
    let alone = linear::run(ctx, "−k_BT ln κ", &[(1.0, &shift)], 0.0, combination)?;
    let kappa = monotone::boltzmann(ctx, "κ", &alone, thermal, 1.0)?;
    Ok(Transmitted {
        rate,
        effective_barrier,
        constant,
        kappa,
        forward_barrier,
        reverse_barrier,
        barrier_shifts,
        carried,
    })
}

/// `E₀(saddle) − Σ E₀(others)` with the records' error sources, read as
/// errors in the electronic energy and so in the zero-point level.
fn zero_point_change(
    ctx: &Ctx,
    label: &str,
    saddle: &State,
    others: &[State],
    combination: qemicore_common::schema::error_term::Combination,
) -> Result<Propagated> {
    let level = |state: &State| Quantity {
        label: state.label.clone(),
        value: state.zero_point_level(),
        sources: state.sources.clone(),
        omitted: state.omitted.clone(),
    };
    let quantities: Vec<Quantity> = std::iter::once(saddle).chain(others).map(level).collect();
    let terms: Vec<(f64, &Quantity)> = quantities
        .iter()
        .enumerate()
        .map(|(at, quantity)| (if at == 0 { 1.0 } else { -1.0 }, quantity))
        .collect();
    linear::run(ctx, label, &terms, 0.0, combination)
}

/// The displacement of a source at the standardized position `u ∈ [−1, 1]`:
/// `u·at_upper` above the centre and `−u·at_lower` below it, the convention of
/// [`qemicore_uq::propagate`].
fn displacement(u: f64, (at_upper, at_lower): (f64, f64)) -> f64 {
    if u >= 0.0 {
        u * at_upper
    } else {
        -u * at_lower
    }
}

/// The standardized positions probed along a source, ascending, the centre
/// and both ends included.
fn positions() -> Vec<f64> {
    #[allow(clippy::cast_precision_loss)]
    let side = PROBES_PER_SIDE as f64;
    #[allow(clippy::cast_precision_loss)]
    (0..=2 * PROBES_PER_SIDE)
        .map(|k| (k as f64 - side) / side)
        .collect()
}

/// Whether `values`, taken at ascending positions, are ordered as their two
/// ends are, to within `slack`.
fn ordered(values: &[f64], slack: f64) -> bool {
    let (Some(first), Some(last)) = (values.first(), values.last()) else {
        return true;
    };
    let rising = last >= first;
    values.windows(2).all(|pair| {
        let step = pair[1] - pair[0];
        if rising {
            step >= -slack
        } else {
            step <= slack
        }
    })
}

/// What re-evaluating the correction needs.
struct Probe<'c> {
    ctx: &'c Ctx,
    model: Model,
    temperature: f64,
    thermal: f64,
    kappa0: f64,
}

impl Probe<'_> {
    /// `κ` of the rate's model with its parameters moved.
    fn kappa(&self, wavenumber: f64, forward: f64, reverse: f64) -> Result<f64> {
        let model = match self.model {
            Model::None => Model::None,
            Model::Wigner { .. } => Model::Wigner {
                imaginary_wavenumber: wavenumber,
            },
            Model::Eckart { .. } => Model::Eckart {
                imaginary_wavenumber: wavenumber,
                forward_barrier: forward,
                reverse_barrier: reverse,
            },
        };
        Ok(tunnelling::run(self.ctx, model, self.temperature)?.kappa)
    }

    /// `−k_BT ln(κ/κ₀)`: a change of `κ` on the energy scale.
    fn on_energy(&self, kappa: f64) -> f64 {
        -self.thermal * (kappa / self.kappa0).ln()
    }

    fn centre(&self) -> (f64, f64, f64) {
        match self.model {
            Model::None => (f64::NAN, f64::NAN, f64::NAN),
            Model::Wigner {
                imaginary_wavenumber,
            } => (imaginary_wavenumber, f64::NAN, f64::NAN),
            Model::Eckart {
                imaginary_wavenumber,
                forward_barrier,
                reverse_barrier,
            } => (imaginary_wavenumber, forward_barrier, reverse_barrier),
        }
    }

    /// Evaluate `G_eff − G_eff(centre)` along one source and check that its
    /// extremes are at its ends; returns `κ` at the upper and lower ends.
    fn along(
        &self,
        id: &str,
        energy: (f64, f64),
        at: &dyn Fn(f64) -> Result<f64>,
    ) -> Result<(f64, f64)> {
        let mut values = Vec::with_capacity(2 * PROBES_PER_SIDE + 1);
        let (mut upper, mut lower) = (self.kappa0, self.kappa0);
        for u in positions() {
            self.ctx.check_cancelled()?;
            #[allow(clippy::float_cmp)]
            let kappa = if u == 0.0 { self.kappa0 } else { at(u)? };
            if u >= 1.0 {
                upper = kappa;
            } else if u <= -1.0 {
                lower = kappa;
            }
            values.push(displacement(u, energy) + self.on_energy(kappa));
        }
        if !ordered(&values, MONOTONE_SLACK * self.thermal) {
            return Err(invalid(
                "transmission.monotone",
                format!(
                    "ΔG‡ − kT ln κ is not monotone along the error source {id:?}: it turns inside \
                     the source's range, so the values at its extremes would understate its \
                     reach. Probed deviations, lower end to upper end, in Hartree: {values:?}. \
                     Narrow the source, or split it into terms over which κ is monotone"
                ),
            ));
        }
        Ok((upper, lower))
    }

    /// One source on `−k_BT ln κ` per source on the imaginary wavenumber.
    fn wavenumber_sources(&self, given: &[Source]) -> Result<Vec<Source>> {
        let (centre, forward, reverse) = self.centre();
        let mut carried = Vec::with_capacity(given.len());
        for source in given {
            self.ctx.check_cancelled()?;
            let ends = [centre + source.at_upper, centre + source.at_lower];
            if !(source.at_upper.is_finite() && source.at_lower.is_finite())
                || ends.iter().any(|end| *end >= 0.0)
            {
                return Err(invalid(
                    "transmission.wavenumber_sources",
                    format!(
                        "the error source {:?} moves the imaginary wavenumber of {centre} cm⁻¹ by \
                         ({:+}, {:+}) cm⁻¹, which is not finite or reaches a real wavenumber, \
                         where there is no saddle and no transmission coefficient",
                        source.id, source.at_upper, source.at_lower
                    ),
                ));
            }
            let offsets = (source.at_upper, source.at_lower);
            let at = |u: f64| self.kappa(centre + displacement(u, offsets), forward, reverse);
            let (upper, lower) = self.along(&source.id, (0.0, 0.0), &at)?;
            carried.push(Source {
                at_upper: self.on_energy(upper),
                at_lower: self.on_energy(lower),
                ..source.clone()
            });
        }
        Ok(carried)
    }

    /// One source on `−k_BT ln κ` per source on the records that fix the
    /// Eckart barrier, with the record of how each moved it.
    fn barrier_sources(
        &self,
        barrier: &Propagated,
        reverse: &Propagated,
    ) -> Result<(Vec<Source>, Vec<BarrierShift>)> {
        let (centre, forward0, reverse0) = self.centre();
        // Every identity on ΔG‡ (and so on V₁, which has the same records
        // and coefficients), then those on V₂ alone.
        let mut moved: Vec<(Source, (f64, f64), (f64, f64))> = barrier
            .contributions
            .iter()
            .map(|c| {
                let d = (c.source.at_upper, c.source.at_lower);
                (c.source.clone(), d, (0.0, 0.0))
            })
            .collect();
        for c in &reverse.contributions {
            let e = (c.source.at_upper, c.source.at_lower);
            match moved
                .iter_mut()
                .find(|(source, _, _)| source.id == c.source.id)
            {
                Some(entry) => entry.2 = e,
                None => moved.push((c.source.clone(), (0.0, 0.0), e)),
            }
        }
        let mut sources = Vec::with_capacity(moved.len());
        let mut shifts = Vec::with_capacity(moved.len());
        for (template, d, e) in moved {
            self.ctx.check_cancelled()?;
            for (side, value) in [
                ("forward", forward0 + d.0),
                ("forward", forward0 + d.1),
                ("reverse", reverse0 + e.0),
                ("reverse", reverse0 + e.1),
            ] {
                if !(value.is_finite() && value > 0.0) {
                    return Err(invalid(
                        "transmission.barrier_sources",
                        format!(
                            "at an extreme of the error source {:?} the {side} barrier is {value} \
                             Ha: no barrier is left on that side, and the Eckart κ is not \
                             defined there",
                            template.id
                        ),
                    ));
                }
            }
            let at = |u: f64| {
                self.kappa(
                    centre,
                    forward0 + displacement(u, d),
                    reverse0 + displacement(u, e),
                )
            };
            let (upper, lower) = self.along(&template.id, d, &at)?;
            shifts.push(BarrierShift {
                id: template.id.clone(),
                forward: d,
                reverse: e,
                kappa: (upper, lower),
            });
            sources.push(Source {
                at_upper: self.on_energy(upper),
                at_lower: self.on_energy(lower),
                ..template
            });
        }
        Ok((sources, shifts))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_probe_positions_are_symmetric_and_end_at_the_extremes() {
        let u = positions();
        assert_eq!(u.len(), 2 * PROBES_PER_SIDE + 1);
        assert_eq!(u[0].to_bits(), (-1.0_f64).to_bits());
        assert_eq!(u[PROBES_PER_SIDE].to_bits(), 0.0_f64.to_bits());
        assert_eq!(u[2 * PROBES_PER_SIDE].to_bits(), 1.0_f64.to_bits());
        // The convention of the propagation layer: u·at_upper above, −u·at_lower below.
        assert!((displacement(1.0, (0.3, -0.2)) - 0.3).abs() < 1e-16);
        assert!((displacement(-1.0, (0.3, -0.2)) + 0.2).abs() < 1e-16);
        assert!((displacement(-0.5, (0.3, -0.2)) + 0.1).abs() < 1e-16);
    }

    #[test]
    fn a_sequence_that_turns_is_not_ordered_and_noise_is_forgiven() {
        assert!(ordered(&[-2.0, -1.0, 0.0, 0.5, 3.0], 0.0));
        assert!(ordered(&[3.0, 0.5, 0.0, -1.0], 0.0));
        assert!(ordered(&[0.0, 0.0, 0.0], 0.0));
        // A turning point inside the range: both ends above the centre.
        assert!(!ordered(&[1.0, 0.2, 0.0, 0.3, 1.2], 0.0));
        assert!(!ordered(&[-1.0, 0.0, -0.5], 0.1));
        // A reversal below the slack is noise.
        assert!(ordered(&[-1.0, 0.0, -1e-13, 1.0], 1e-12));
        assert!(!ordered(&[-1.0, 0.0, -1e-11, 1.0], 1e-12));
    }
}
