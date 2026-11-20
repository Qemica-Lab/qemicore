//! pKa from a thermodynamic cycle through the gas phase.
//!
//! ```text
//! HA(aq) → A⁻(aq) + H⁺(aq)        pKa = ΔG°_aq / (k_BT ln 10)
//! ```
//!
//! with `ΔG°_aq` at the one-molar standard state.
//!
//! # Two routes, and why the second exists
//!
//! **Direct.** Each species' free energy in solution is its gas-phase free
//! energy plus its solvation free energy ([`super::solution`]), the proton's
//! among them. The proton is where this route is fragile: its gas-phase free
//! energy is exact statistical mechanics ([`proton_gas`] computes it from the
//! Sackur–Tetrode equation: −6.27 kcal/mol at 298.15 K and one atmosphere,
//! usually quoted as −6.28 from its two terms rounded separately), but
//! its solvation free energy cannot be measured for a single ion and the
//! literature values differ by several kilocalories per mole — several pKa
//! units. So both are **required inputs with their own error sources**.
//! Nothing here supplies a default, and the result echoes what was used.
//!
//! **Relative** (isodesmic). `HA + Ref⁻ → A⁻ + HRef` against an acid of known
//! pKa: `pKa(HA) = pKa(HRef) + ΔG°_exch/(k_BT ln 10)`. The proton drops out,
//! and so does much of the solvation model's error when the reference
//! resembles the acid — which the propagated interval shows only if the
//! caller gives the shared error sources one identity.
//!
//! # The standard state
//!
//! Every species is brought to one mole per litre before the cycle is summed,
//! by the bookkeeping in [`super::solution`]. For the direct cycle from
//! one-atmosphere gas-phase records and fixed-concentration solvation free
//! energies the net correction is the famous `RT ln 24.46` = 1.89 kcal/mol; it
//! is computed, reported as [`Acidity::standard_state_correction`], and zero
//! for the relative route, where the mole numbers balance.
//!
//! # Linear, so exact
//!
//! pKa is linear in the free energies, so its interval is exact for the stated
//! error sources. One kilocalorie per mole is 0.73 pKa units at 298.15 K.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::Combination;
use qemicore_common::units::ELECTRON_MASSES_PER_U;
use qemicore_uq::propagate::{Propagated, Quantity, linear};

use super::solution::Solvated;
use super::{StandardState, State, common_temperature, ideal_monatomic, kt};

/// The cycle a pKa is computed by.
#[derive(Debug, Clone, Copy)]
pub enum Scheme<'a> {
    /// `HA → A⁻ + H⁺`, with the proton supplied explicitly.
    Direct {
        /// The acid `HA`.
        acid: &'a Solvated,
        /// The conjugate base `A⁻`.
        base: &'a Solvated,
        /// The proton: its gas-phase free energy and its solvation free
        /// energy, each with its own error sources.
        proton: &'a Solvated,
    },
    /// `HA + Ref⁻ → A⁻ + HRef`, against a reference acid of known pKa.
    Relative {
        /// The acid `HA`.
        acid: &'a Solvated,
        /// The conjugate base `A⁻`.
        base: &'a Solvated,
        /// The reference acid `HRef`.
        reference_acid: &'a Solvated,
        /// Its conjugate base `Ref⁻`.
        reference_base: &'a Solvated,
        /// The reference acid's pKa, with its own (experimental) error sources.
        reference_pka: &'a Quantity,
    },
}

/// A cycle and the rule for combining its error sources.
#[derive(Debug, Clone, Copy)]
pub struct Input<'a> {
    /// The cycle.
    pub scheme: Scheme<'a>,
    /// Rule combining distinct error sources.
    pub combination: Combination,
}

/// Which route produced a pKa.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    /// The direct cycle with an explicit proton.
    Direct,
    /// The relative cycle against a reference acid.
    Relative,
}

/// A pKa with its interval and the conventions it rests on.
#[derive(Debug, Clone, PartialEq)]
pub struct Acidity {
    /// Temperature, Kelvin.
    pub temperature: f64,
    /// Which cycle.
    pub route: Route,
    /// The pKa, with its propagated interval.
    pub pka: Propagated,
    /// The cycle's free energy in solution at [`Acidity::standard_state`],
    /// Hartree: deprotonation for the direct route, proton exchange with the
    /// reference for the relative one. The energy a pKa target resolves to.
    pub free_energy: Propagated,
    /// The standard state every species was brought to: one mole per litre.
    pub standard_state: StandardState,
    /// Net standard-state correction that entered the free energy, Hartree.
    pub standard_state_correction: f64,
    /// The proton's free energy in solution as used, Hartree; `None` on the
    /// relative route, where it cancels.
    pub proton_free_energy: Option<f64>,
}

/// The pKa of `input`.
///
/// # Errors
/// Returns [`qemicore_common::QError::InvalidInput`] for records at different temperatures, a
/// species listed twice, a malformed record or reference pKa, or a solvation
/// convention that does not fit its gas-phase record; and propagates
/// cancellation.
pub fn run(ctx: &Ctx, input: &Input<'_>) -> Result<Acidity> {
    ctx.check_cancelled()?;
    let combination = input.combination;
    // Signed species of the cycle, products positive.
    let (species, route, reference): (Vec<(f64, &Solvated)>, _, _) = match input.scheme {
        Scheme::Direct { acid, base, proton } => (
            vec![(1.0, base), (1.0, proton), (-1.0, acid)],
            Route::Direct,
            None,
        ),
        Scheme::Relative {
            acid,
            base,
            reference_acid,
            reference_base,
            reference_pka,
        } => (
            vec![
                (1.0, base),
                (1.0, reference_acid),
                (-1.0, acid),
                (-1.0, reference_base),
            ],
            Route::Relative,
            Some(reference_pka),
        ),
    };
    let temperature = common_temperature("acidity", species.iter().map(|(_, s)| &s.gas))?;
    let standard_state = StandardState::MOLAR;

    let mut correction = 0.0;
    let mut in_solution = Vec::with_capacity(species.len());
    for (coefficient, solvated) in &species {
        ctx.check_cancelled()?;
        let dissolved = solvated.in_solution(ctx, 1.0, combination)?;
        correction += coefficient * dissolved.standard_state_correction;
        in_solution.push((*coefficient, dissolved.free_energy));
    }
    let terms: Vec<(f64, &Quantity)> = in_solution.iter().map(|(c, q)| (*c, q)).collect();
    let free_energy = linear::run(ctx, "ΔG°(aq)", &terms, 0.0, combination)?;

    let per_unit = (kt(temperature) * std::f64::consts::LN_10).recip();
    let cycle = free_energy.as_quantity()?;
    let pka = match reference {
        None => linear::run(ctx, "pKa", &[(per_unit, &cycle)], 0.0, combination)?,
        Some(reference_pka) => linear::run(
            ctx,
            "pKa",
            &[(per_unit, &cycle), (1.0, reference_pka)],
            0.0,
            combination,
        )?,
    };
    Ok(Acidity {
        temperature,
        route,
        pka,
        free_energy,
        standard_state,
        standard_state_correction: correction,
        proton_free_energy: (route == Route::Direct).then(|| in_solution[1].1.value),
    })
}

/// The gas-phase record of the bare proton at `temperature` and `pressure`
/// (Pascals): an ideal gas of structureless particles, `H = 5/2 k_BT`, entropy
/// from the Sackur–Tetrode equation, with the proton at rest as the zero of
/// energy.
///
/// Computed, not tabulated: the mass is the hydrogen-1 atomic mass of
/// `qemicore_mol` less one electron (the 13.6 eV binding energy is below that
/// table's last digit). No nuclear-spin degeneracy is counted, as is
/// conventional. The record carries no error sources; the ideal-gas value is
/// exact, and a caller who disagrees supplies their own record.
///
/// # Errors
/// Returns [`qemicore_common::QError::InvalidInput`] for a non-positive or non-finite
/// temperature or pressure.
pub fn proton_gas(temperature: f64, pressure: f64) -> Result<State> {
    let hydrogen = qemicore_mol::element::mass(1)? * ELECTRON_MASSES_PER_U;
    ideal_monatomic("H+", hydrogen - 1.0, 1, temperature, pressure)
}
