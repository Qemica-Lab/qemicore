//! Cited reference values a solution-phase answer is anchored to: the
//! proton's absolute solvation free energy and the absolute potential of the
//! standard hydrogen electrode.
//!
//! # Why these are named data and not defaults
//!
//! Neither number can be measured for a single ion, and the literature
//! disagrees by kilocalories per mole and tenths of a volt — several pKa
//! units, a tenth of a volt on every potential. [`super::acidity`] and
//! [`super::redox`] therefore take both as inputs with their own error
//! sources and supply no default. This module is the other half of that
//! rule: a short table of values a caller may *name*, each with the source it
//! is quoted from, the convention it is stated in, and the literature's own
//! uncertainty as an asymmetric error term. Naming one is choosing it; the
//! interval it carries is never zero.
//!
//! # The values
//!
//! - **`tissandier1998`**: `ΔG*_solv(H⁺) = −265.9 kcal/mol`, a transfer
//!   between gas and water at one mole per litre each (the fixed-concentration
//!   convention of [`super::solution`]). The value of Tissandier et al., J.
//!   Phys. Chem. A 102, 7787 (1998), from the cluster-pair approximation —
//!   reported there as −264.0 kcal/mol from a one-bar gas, which is the same
//!   transfer with the change of standard state inside it — as adopted by
//!   Kelly, Cramer and Truhlar, J. Phys. Chem. B 110, 16066 (2006), who
//!   "estimate an uncertainty for the absolute aqueous solvation free energy
//!   of the proton of no less than 2 kcal/mol". The term is that ±2 kcal/mol,
//!   the stated lower bound on the uncertainty and so the narrowest honest
//!   width; the same paper reports subsets of its own data moving the value
//!   by up to 7.6 kcal/mol.
//! - **`she-kelly2006`**: the absolute potential of the standard hydrogen
//!   electrode, `4.28 V`, which Kelly, Cramer and Truhlar (2006) state the
//!   proton value above determines, with the electron's integrated heat
//!   capacity and entropy from Boltzmann statistics (Kelly, Cramer and
//!   Truhlar, J. Phys. Chem. B 111, 408 (2007), give 4.24 V from Fermi–Dirac
//!   statistics and 4.28 V from Boltzmann). Its term is asymmetric: below,
//!   the proton value's ±2 kcal/mol carried to volts (`2 kcal/mol / F`, from
//!   the constants of [`qemicore_common::units`]); above, up to the 4.44 V
//!   recommended by Trasatti, Pure Appl. Chem. 58, 955 (1986), which is the
//!   *real* potential — the surface potential of water included — and the
//!   value most tables quote. The two definitions differ by the quantity the
//!   continuum models leave out, so the range spans both.

use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::units::{Energy, HARTREE_PER_EV};
use qemicore_common::{QError, Result};

use super::redox::ElectronConvention;

/// The proton's solvation free energy, `kcal/mol`, gas at 1 M to water at
/// 1 M: Tissandier et al. (1998) as adopted by Kelly, Cramer and Truhlar
/// (2006).
pub const PROTON_SOLVATION_KCAL: f64 = -265.9;

/// The stated lower bound on that value's uncertainty, `kcal/mol` (Kelly,
/// Cramer and Truhlar 2006).
pub const PROTON_UNCERTAINTY_KCAL: f64 = 2.0;

/// The absolute potential of the standard hydrogen electrode that value
/// determines, volts, electron counted by Boltzmann statistics (Kelly,
/// Cramer and Truhlar 2006).
pub const SHE_ABSOLUTE_VOLTS: f64 = 4.28;

/// The IUPAC-recommended real absolute potential of the standard hydrogen
/// electrode, volts (Trasatti 1986): the upper end of the range.
pub const SHE_REAL_VOLTS: f64 = 4.44;

/// The pressure the named proton's gas-phase record is computed at, Pascals:
/// one atmosphere. At fixed concentration the record is brought to one mole
/// per litre whatever its pressure, so the answer does not depend on it.
pub const PROTON_GAS_PRESSURE: f64 = super::ATMOSPHERE_PASCAL;

/// A named proton reference.
#[derive(Debug, Clone, PartialEq)]
pub struct ProtonReference {
    /// The name a job gives it.
    pub name: &'static str,
    /// The solvation free energy, Hartree, at fixed concentration.
    pub solvation_free_energy: f64,
    /// Its literature uncertainty, Hartree, with the citation as its source.
    pub term: ErrorTerm,
    /// The pressure of the gas-phase proton's record, Pascals.
    pub gas_pressure: f64,
}

/// A named absolute potential of a reference electrode.
#[derive(Debug, Clone, PartialEq)]
pub struct ElectrodeReference {
    /// The name a job gives it.
    pub name: &'static str,
    /// What a result calls it, with its source.
    pub label: &'static str,
    /// The absolute potential, volts.
    pub absolute_potential: f64,
    /// Its literature range, volts, with the citations as its source.
    pub term: ErrorTerm,
    /// The electron convention the value was derived under.
    pub convention: ElectronConvention,
}

/// The names [`proton`] knows.
pub const PROTON_NAMES: [&str; 1] = ["tissandier1998"];

/// The names [`electrode`] knows.
pub const ELECTRODE_NAMES: [&str; 1] = ["she-kelly2006"];

/// The proton reference called `name`.
///
/// # Errors
/// Returns [`QError::InvalidInput`] naming the known references for any
/// other name.
pub fn proton(name: &str) -> Result<ProtonReference> {
    match name {
        "tissandier1998" => Ok(ProtonReference {
            name: PROTON_NAMES[0],
            solvation_free_energy: Energy::kcal_per_mol(PROTON_SOLVATION_KCAL).as_hartree(),
            term: ErrorTerm {
                source: Some(
                    "absolute aqueous solvation free energy of the proton, -265.9 kcal/mol at \
                     1 M (gas) -> 1 M (aq): Tissandier et al., J. Phys. Chem. A 102, 7787 \
                     (1998), as adopted by Kelly, Cramer and Truhlar, J. Phys. Chem. B 110, \
                     16066 (2006), whose stated uncertainty of no less than 2 kcal/mol this \
                     term is"
                        .into(),
                ),
                ..ErrorTerm::symmetric(
                    TermKind::Method,
                    Energy::kcal_per_mol(PROTON_UNCERTAINTY_KCAL).as_hartree(),
                    ConfidenceBasis::Heuristic,
                )
            },
            gas_pressure: PROTON_GAS_PRESSURE,
        }),
        other => Err(unknown("proton_reference", other, &PROTON_NAMES)),
    }
}

/// The electrode reference called `name`.
///
/// # Errors
/// Returns [`QError::InvalidInput`] naming the known references for any
/// other name.
pub fn electrode(name: &str) -> Result<ElectrodeReference> {
    match name {
        "she-kelly2006" => {
            // The proton value's uncertainty, as a potential: one electron
            // moved through 2 kcal/mol is 2 kcal/mol / F volts.
            let below = Energy::kcal_per_mol(PROTON_UNCERTAINTY_KCAL).as_hartree() / HARTREE_PER_EV;
            Ok(ElectrodeReference {
                name: ELECTRODE_NAMES[0],
                label: "SHE, 4.28 V absolute (Kelly, Cramer and Truhlar 2006)",
                absolute_potential: SHE_ABSOLUTE_VOLTS,
                term: ErrorTerm {
                    source: Some(
                        "absolute potential of the standard hydrogen electrode, 4.28 V with the \
                         electron by Boltzmann statistics: Kelly, Cramer and Truhlar, J. Phys. \
                         Chem. B 110, 16066 (2006). Below: the proton solvation free energy's 2 \
                         kcal/mol as a potential. Above: to the 4.44 V real potential \
                         recommended by Trasatti, Pure Appl. Chem. 58, 955 (1986)"
                            .into(),
                    ),
                    ..ErrorTerm::asymmetric(
                        TermKind::Method,
                        below,
                        SHE_REAL_VOLTS - SHE_ABSOLUTE_VOLTS,
                        ConfidenceBasis::Heuristic,
                    )
                },
                convention: ElectronConvention::Boltzmann,
            })
        }
        other => Err(unknown("electrode_reference", other, &ELECTRODE_NAMES)),
    }
}

fn unknown(field: &str, given: &str, names: &[&str]) -> QError {
    QError::InvalidInput {
        field: format!("answer.{field}"),
        message: format!(
            "no reference is named {given:?}; the named references are {}. Or supply the \
             value with its own error terms",
            names.join(", ")
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_named_values_are_the_cited_ones_with_their_widths() {
        let proton = proton("tissandier1998").unwrap();
        let kcal = 627.509_474_063_1;
        assert!((proton.solvation_free_energy * kcal + 265.9).abs() < 1e-10);
        assert!((proton.term.minus * kcal - 2.0).abs() < 1e-10);
        assert!((proton.term.plus * kcal - 2.0).abs() < 1e-10);
        assert!(proton.term.source.as_deref().unwrap().contains("7787"));

        let she = electrode("she-kelly2006").unwrap();
        assert_eq!(she.absolute_potential.to_bits(), 4.28_f64.to_bits());
        // 2 kcal/mol over the Faraday constant, from SI values written here:
        // 2 × 4184 J/mol / 96485.33212 C/mol.
        let volts = 2.0 * 4184.0 / 96_485.332_12;
        assert!((she.term.minus - volts).abs() < 1e-6, "{}", she.term.minus);
        assert!((she.term.plus - 0.16).abs() < 1e-12);
        assert_eq!(she.convention, ElectronConvention::Boltzmann);

        for (error, field) in [
            (
                super::proton("marcus").unwrap_err(),
                "answer.proton_reference",
            ),
            (
                super::electrode("she").unwrap_err(),
                "answer.electrode_reference",
            ),
        ] {
            assert!(matches!(&error, QError::InvalidInput { field: f, .. } if f == field));
        }
    }
}
