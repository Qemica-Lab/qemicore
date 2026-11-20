//! A species in solution, assembled from a gas-phase free energy and a
//! solvation free energy — with the standard states of both made explicit.
//!
//! # The bookkeeping this exists for
//!
//! A thermodynamic cycle through the gas phase adds three kinds of number: a
//! gas-phase free energy at some pressure, a solvation free energy, and a
//! correction between the gas standard state and the solution's. The third is
//! `RT ln(24.46)` = 1.89 kcal/mol per species at 298.15 K from one atmosphere
//! to one molar, and it is applied zero times or twice more often than any
//! other error in computed pKa values — because whether a solvation free
//! energy already contains it depends on a convention its number does not show.
//!
//! So a [`Solvation`] must say which it is:
//!
//! - [`SolvationConvention::FixedConcentration`]: transfer between gas and
//!   solution **at the same concentration** (the Ben-Naim convention). This is
//!   what a continuum model returns, and what tables quoting
//!   "1 M (gas) → 1 M (aq)" contain. The gas-phase free energy is first brought
//!   to the solution's concentration, whatever state its record is in.
//! - [`SolvationConvention::GasToSolution`]: transfer from an ideal gas at a
//!   stated pressure to a solution at a stated molarity — the convention of
//!   tables quoting "1 atm (gas) → 1 M (aq)". The change of standard state is
//!   already inside the number; the gas-phase record must be at exactly that
//!   pressure, and anything else is refused rather than corrected.
//!
//! Either way the correction that was applied is reported
//! ([`InSolution::standard_state_correction`]), so a cycle's total can be read
//! off the result instead of trusted.
//!
//! Everything is an ideal gas and an ideal solution: activity coefficients are
//! one.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::Combination;
use qemicore_uq::propagate::{Quantity, linear};

use super::{StandardState, State, invalid, kt};

/// What a solvation free energy is a transfer between.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SolvationConvention {
    /// Gas and solution at the same concentration.
    FixedConcentration,
    /// An ideal gas at `pressure` (Pascals) to a solution at `molarity` (mol/L).
    GasToSolution {
        /// Gas-side pressure, Pascals.
        pressure: f64,
        /// Solution-side concentration, mol/L.
        molarity: f64,
    },
}

/// A solvation free energy, in Hartree, with its convention and error sources.
///
/// It holds at the temperature of the gas-phase record it is paired with; that
/// is the caller's statement, since a solvation free energy carries no
/// temperature of its own here.
#[derive(Debug, Clone, PartialEq)]
pub struct Solvation {
    /// The free energy of transfer, Hartree.
    pub free_energy: Quantity,
    /// What it is a transfer between.
    pub convention: SolvationConvention,
}

/// A species as a gas-phase record plus its solvation free energy.
#[derive(Debug, Clone, PartialEq)]
pub struct Solvated {
    /// The gas-phase record.
    pub gas: State,
    /// The solvation free energy.
    pub solvation: Solvation,
}

/// A species' free energy in solution at a stated concentration.
#[derive(Debug, Clone, PartialEq)]
pub struct InSolution {
    /// The free energy, Hartree, with the error sources of both parts.
    pub free_energy: Quantity,
    /// The standard-state correction that was added, Hartree.
    pub standard_state_correction: f64,
}

impl Solvated {
    /// The free energy in solution at `molarity` mol/L.
    ///
    /// # Errors
    /// Returns [`qemicore_common::QError::InvalidInput`] for a malformed
    /// record, solvation free energy or concentration, and for a
    /// [`SolvationConvention::GasToSolution`] whose pressure is not the
    /// gas-phase record's standard state.
    pub fn in_solution(
        &self,
        ctx: &Ctx,
        molarity: f64,
        combination: Combination,
    ) -> Result<InSolution> {
        self.gas.validate()?;
        let target = StandardState::Solution { molarity };
        target.validate()?;
        let temperature = self.gas.temperature;
        let from = match self.solvation.convention {
            SolvationConvention::FixedConcentration => {
                self.gas.standard_state.concentration(temperature)
            }
            SolvationConvention::GasToSolution {
                pressure,
                molarity: stated,
            } => {
                let gas_side = StandardState::Gas { pressure };
                gas_side.validate()?;
                StandardState::Solution { molarity: stated }.validate()?;
                if !self.gas.standard_state.matches(&gas_side) {
                    return Err(invalid(
                        &format!("solution.{}", self.gas.label),
                        format!(
                            "the solvation free energy is a transfer from an ideal gas at \
                             {pressure} Pa, and the gas-phase record is referred to {}. The \
                             change of standard state would be missing or applied twice; bring \
                             the record to that pressure, or state the solvation free energy at \
                             fixed concentration",
                            self.gas.standard_state.describe()
                        ),
                    ));
                }
                stated
            }
        };
        let standard_state_correction = kt(temperature) * (molarity / from).ln();
        let gas = self.gas.free_energy();
        let free_energy = linear::run(
            ctx,
            &self.gas.label,
            &[(1.0, &gas), (1.0, &self.solvation.free_energy)],
            standard_state_correction,
            combination,
        )?
        .as_quantity()?;
        Ok(InSolution {
            free_energy,
            standard_state_correction,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::answers::{ATMOSPHERE_PASCAL, ideal_monatomic};

    const KCAL: f64 = 1.0 / 627.509_474_063_1;

    fn species(state: StandardState) -> State {
        ideal_monatomic("X", 20_000.0, 1, 298.15, ATMOSPHERE_PASCAL)
            .unwrap()
            .at_standard_state(state)
            .unwrap()
    }

    fn solvated(gas: State, convention: SolvationConvention, kcal: f64) -> Solvated {
        Solvated {
            gas,
            solvation: Solvation {
                free_energy: Quantity::exact("ΔG_solv", kcal * KCAL),
                convention,
            },
        }
    }

    /// The two conventions describe one physical transfer, so they must agree:
    /// a `1 atm → 1 M` solvation free energy is the fixed-concentration one
    /// plus `RT ln 24.465`, 1.894 kcal/mol at 298.15 K from the ideal-gas law.
    #[test]
    fn both_conventions_give_one_free_energy_in_solution() {
        let ctx = Ctx::new();
        let r: f64 = 1.380_649e-23 * 6.022_140_76e23;
        let shift = r * 298.15 * (r * 298.15 / 101_325.0 * 1000.0).ln() / 4184.0;
        assert!((shift - 1.894).abs() < 1e-3);

        let atmosphere = species(StandardState::ATMOSPHERE);
        let fixed = solvated(
            atmosphere.clone(),
            SolvationConvention::FixedConcentration,
            -5.0,
        )
        .in_solution(&ctx, 1.0, Combination::Linear)
        .unwrap();
        assert!((fixed.standard_state_correction / KCAL - shift).abs() < 1e-8);
        let stated = SolvationConvention::GasToSolution {
            pressure: ATMOSPHERE_PASCAL,
            molarity: 1.0,
        };
        let combined = solvated(atmosphere.clone(), stated, -5.0 + shift)
            .in_solution(&ctx, 1.0, Combination::Linear)
            .unwrap();
        assert_eq!(
            combined.standard_state_correction.to_bits(),
            0.0_f64.to_bits()
        );
        assert!((combined.free_energy.value - fixed.free_energy.value).abs() < 1e-11);

        // A gas record already at 1 M needs no correction at fixed
        // concentration, and gives the same answer again.
        let molar = solvated(
            species(StandardState::MOLAR),
            SolvationConvention::FixedConcentration,
            -5.0,
        )
        .in_solution(&ctx, 1.0, Combination::Linear)
        .unwrap();
        assert!(molar.standard_state_correction.abs() < 1e-18);
        assert!((molar.free_energy.value - fixed.free_energy.value).abs() < 1e-11);

        // Paired with a 1 atm → 1 M solvation free energy it would count the
        // change of standard state twice, and is refused; so is one bar.
        for state in [StandardState::MOLAR, StandardState::BAR] {
            assert!(
                solvated(species(state), stated, -5.0 + shift)
                    .in_solution(&ctx, 1.0, Combination::Linear)
                    .is_err()
            );
        }
        assert!(
            solvated(atmosphere, SolvationConvention::FixedConcentration, -5.0)
                .in_solution(&ctx, 0.0, Combination::Linear)
                .is_err()
        );
    }
}
