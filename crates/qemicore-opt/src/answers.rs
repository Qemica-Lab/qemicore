//! Answers, not energies.
//!
//! # What this layer is
//!
//! [`crate::thermo`] ends at a free energy. A chemist's question begins there:
//! how fast, how far, at what pH, at what potential. Each module here is one of
//! the relations that turns free energies into such an answer —
//!
//! - [`tst`]: a rate constant by canonical transition-state theory, with its
//!   Arrhenius and Eyring parameters;
//! - [`tunnelling`]: the Wigner and Eckart transmission coefficients it uses;
//! - [`transmission`]: the rate's interval with the transmission
//!   coefficient's own uncertainty carried — the imaginary wavenumber's and,
//!   for Eckart, the barrier heights';
//! - [`equilibrium`]: an equilibrium constant, its temperature dependence, and
//!   conformer populations;
//! - [`acidity`]: a pKa by the direct or the relative thermodynamic cycle;
//! - [`redox`]: a reduction potential against a stated reference electrode;
//! - [`references`]: the cited proton and electrode values a caller may name,
//!   each with its literature range as an error term;
//! - [`target`]: the inverse problem, a tolerance on the answer resolved to a
//!   tolerance on the energy that governs it
//!
//! — and its defining property is this: every answer carries an
//! interval propagated from the energy budget *through the relation*
//! ([`qemicore_uq::propagate`]), keeps the weakest confidence basis that went
//! into it, and says which energy to improve.
//!
//! # Every input is plain data
//!
//! A [`State`] is a record of numbers — an electronic energy, the thermal
//! corrections [`crate::thermo`] produced for it, the conditions they hold at,
//! and the error sources on its free energy. Nothing here runs a calculation
//! or reads a job. That is what lets one saddle and two minima be recombined at
//! another temperature, in another cycle, or against another reference without
//! touching the chemistry that produced them.
//!
//! # Standard states are data too, and never implicit
//!
//! A free energy is a number *at a standard state*. [`crate::thermo`] reports
//! an ideal gas at a stated pressure; a rate in `M⁻¹ s⁻¹` or a pKa wants one
//! mole per litre. The difference, `RT ln(24.46)` = 1.89 kcal/mol at 298.15 K
//! from one atmosphere, is the commonest silent error in computed solution
//! thermochemistry, so every [`State`] carries its [`StandardState`], every
//! conversion is an explicit call ([`State::at_standard_state`]) and every
//! result states the convention it is reported in.
//!
//! # Units and constants
//!
//! Atomic units throughout: Hartree per molecule for every energy, Hartree per
//! Kelvin for entropy. Rates, concentrations, pressures and potentials are in
//! the SI-derived units a chemist reads, named on each field. Every conversion
//! is built from [`qemicore_common::units`]; the Avogadro constant, which that
//! module does not name, is recovered from two it does ([`AVOGADRO`]).

use qemicore_common::schema::error_term::Combination;
use qemicore_common::units::{
    BOLTZMANN_HARTREE_PER_KELVIN, FS_PER_ATOMIC_TIME, HARTREE_PER_KJ_MOL, JOULES_PER_HARTREE,
    METRES_PER_BOHR, STANDARD_PRESSURE_PASCAL,
};
use qemicore_common::{QError, Result};
use qemicore_uq::propagate::{Propagated, Quantity, Source, linear};

use crate::thermo::Thermochemistry;

pub mod acidity;
pub mod equilibrium;
mod quadrature;
pub mod redox;
pub mod references;
pub mod solution;
pub mod target;
pub mod transmission;
pub mod tst;
pub mod tunnelling;

/// The Avogadro constant, per mole.
///
/// Not retyped: [`HARTREE_PER_KJ_MOL`] is `1000 / (N_A · E_h[J])`, so the two
/// constants the units module already holds determine it. A test pins the
/// result against the exact SI value `6.022 140 76 × 10²³`.
pub const AVOGADRO: f64 = 1000.0 / (HARTREE_PER_KJ_MOL * JOULES_PER_HARTREE);

/// One standard atmosphere in Pascals. Exact by definition, not a measurement.
///
/// [`STANDARD_PRESSURE_PASCAL`] is one bar and is what [`crate::thermo`]
/// defaults to; much of the pKa literature, and several programs, use this.
pub const ATMOSPHERE_PASCAL: f64 = 101_325.0;

/// Litres in a cubic metre. Exact.
pub const LITRES_PER_CUBIC_METRE: f64 = 1000.0;

/// Seconds in the atomic unit of time.
pub const SECONDS_PER_ATOMIC_TIME: f64 = FS_PER_ATOMIC_TIME * 1e-15;

/// Largest inconsistency tolerated between a record's `G` and its `H − TS`,
/// in Hartree (about `6 × 10⁻⁴` kcal/mol).
///
/// A record assembled by hand with the entropy in the wrong units fails this
/// by orders of magnitude; one printed to six decimals passes.
pub const CONSISTENCY_TOLERANCE: f64 = 1e-6;

/// Relative agreement required of two temperatures or two pressures that are
/// meant to be the same condition.
pub const CONDITION_TOLERANCE: f64 = 1e-9;

/// What a free energy is referred to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StandardState {
    /// An ideal gas at this pressure, in Pascals.
    Gas {
        /// Pressure in Pascals.
        pressure: f64,
    },
    /// An ideal solution — or an ideal gas — at this concentration, in moles
    /// per litre.
    Solution {
        /// Concentration in mol/L.
        molarity: f64,
    },
}

impl StandardState {
    /// The one-bar ideal gas [`crate::thermo`] defaults to.
    pub const BAR: Self = Self::Gas {
        pressure: STANDARD_PRESSURE_PASCAL,
    };
    /// The one-atmosphere ideal gas.
    pub const ATMOSPHERE: Self = Self::Gas {
        pressure: ATMOSPHERE_PASCAL,
    };
    /// One mole per litre.
    pub const MOLAR: Self = Self::Solution { molarity: 1.0 };

    /// Refuse a standard state nothing can be referred to.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for a non-positive or non-finite
    /// pressure or concentration.
    pub fn validate(&self) -> Result<()> {
        let (name, value) = match *self {
            Self::Gas { pressure } => ("pressure", pressure),
            Self::Solution { molarity } => ("molarity", molarity),
        };
        if value.is_finite() && value > 0.0 {
            Ok(())
        } else {
            Err(invalid(
                "standard_state",
                format!("the standard-state {name} must be positive and finite, got {value}"),
            ))
        }
    }

    /// The standard concentration in mol/L at `temperature`: `p/(RT)` for an
    /// ideal gas, the molarity itself for a solution.
    #[must_use]
    pub fn concentration(&self, temperature: f64) -> f64 {
        match *self {
            Self::Gas { pressure } => {
                let joules = BOLTZMANN_HARTREE_PER_KELVIN * JOULES_PER_HARTREE * temperature;
                pressure / joules / AVOGADRO / LITRES_PER_CUBIC_METRE
            }
            Self::Solution { molarity } => molarity,
        }
    }

    /// Whether two standard states are the same condition.
    #[must_use]
    pub fn matches(&self, other: &Self) -> bool {
        match (*self, *other) {
            (Self::Gas { pressure: a }, Self::Gas { pressure: b })
            | (Self::Solution { molarity: a }, Self::Solution { molarity: b }) => same(a, b),
            _ => false,
        }
    }

    /// The convention in words, for a result to state.
    #[must_use]
    pub fn describe(&self) -> String {
        match *self {
            Self::Gas { pressure } => format!("ideal gas at {pressure} Pa"),
            Self::Solution { molarity } => format!("{molarity} mol/L"),
        }
    }
}

/// A non-fatal statement a result carries about its own validity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Warning {
    /// Stable code, e.g. `TUNNEL_WIGNER_RANGE`.
    pub code: &'static str,
    /// What was found and what to do about it.
    pub message: String,
}

/// One stationary point's free energy, as plain data.
///
/// The thermal fields are **corrections** to the electronic energy, exactly as
/// [`Thermochemistry`] reports them, at `temperature` and `standard_state`.
#[derive(Debug, Clone, PartialEq)]
pub struct State {
    /// Name used in messages and reports. Unique within a relation.
    pub label: String,
    /// Temperature the corrections hold at, in Kelvin.
    pub temperature: f64,
    /// What the free energy and entropy are referred to.
    pub standard_state: StandardState,
    /// Electronic energy, Hartree.
    pub electronic_energy: f64,
    /// Zero-point vibrational energy, Hartree.
    pub zero_point_energy: f64,
    /// `H − E_elec`, Hartree.
    pub enthalpy_correction: f64,
    /// `G − E_elec`, Hartree.
    pub gibbs_correction: f64,
    /// Total entropy, Hartree per Kelvin.
    pub entropy: f64,
    /// The rotational symmetry number already divided into the entropy; `1`
    /// when there is none (an atom, or an unsymmetric molecule).
    pub rotational_symmetry_number: u32,
    /// Error sources on the Gibbs free energy, in Hartree.
    pub sources: Vec<Source>,
    /// Known contributions to that error nobody estimated.
    pub omitted: Vec<String>,
}

impl State {
    /// The record [`crate::thermo`] produced, joined to the electronic energy
    /// it corrects and the error sources on the sum.
    ///
    /// The standard state is the ideal gas at the pressure the thermochemistry
    /// was evaluated at, and the symmetry number is the one it used.
    #[must_use]
    pub fn from_thermochemistry(
        label: impl Into<String>,
        electronic_energy: f64,
        thermo: &Thermochemistry,
        sources: Vec<Source>,
    ) -> Self {
        Self {
            label: label.into(),
            temperature: thermo.conditions.temperature,
            standard_state: StandardState::Gas {
                pressure: thermo.conditions.pressure,
            },
            electronic_energy,
            zero_point_energy: thermo.zero_point_energy,
            enthalpy_correction: thermo.enthalpy,
            gibbs_correction: thermo.gibbs,
            entropy: thermo.entropy.total(),
            rotational_symmetry_number: thermo.symmetry_number.unwrap_or(1),
            sources,
            omitted: Vec::new(),
        }
    }

    /// Gibbs free energy, Hartree.
    #[must_use]
    pub fn gibbs(&self) -> f64 {
        self.electronic_energy + self.gibbs_correction
    }

    /// Enthalpy, Hartree.
    #[must_use]
    pub fn enthalpy(&self) -> f64 {
        self.electronic_energy + self.enthalpy_correction
    }

    /// The zero-point level, `E_elec + ZPE`, Hartree.
    #[must_use]
    pub fn zero_point_level(&self) -> f64 {
        self.electronic_energy + self.zero_point_energy
    }

    /// The Gibbs free energy with its error sources, for propagation.
    #[must_use]
    pub fn free_energy(&self) -> Quantity {
        Quantity {
            label: self.label.clone(),
            value: self.gibbs(),
            sources: self.sources.clone(),
            omitted: self.omitted.clone(),
        }
    }

    /// Refuse a record no relation can be evaluated from.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for a non-positive or non-finite
    /// temperature, an invalid standard state, a non-finite energy, a zero
    /// symmetry number, or a `G` that differs from `H − TS` by more than
    /// [`CONSISTENCY_TOLERANCE`].
    pub fn validate(&self) -> Result<()> {
        let field = format!("state.{}", self.label);
        if !(self.temperature.is_finite() && self.temperature > 0.0) {
            return Err(invalid(
                &field,
                format!(
                    "the temperature must be positive and finite, got {} K",
                    self.temperature
                ),
            ));
        }
        self.standard_state.validate()?;
        if [
            self.electronic_energy,
            self.zero_point_energy,
            self.enthalpy_correction,
            self.gibbs_correction,
            self.entropy,
        ]
        .iter()
        .any(|v| !v.is_finite())
        {
            return Err(invalid(&field, "a non-finite energy or entropy".into()));
        }
        if self.rotational_symmetry_number == 0 {
            return Err(invalid(
                &field,
                "a rotational symmetry number of zero; write 1 for none".into(),
            ));
        }
        let implied = self.enthalpy_correction - self.temperature * self.entropy;
        if (self.gibbs_correction - implied).abs() > CONSISTENCY_TOLERANCE {
            return Err(invalid(
                &field,
                format!(
                    "the free-energy correction {} Ha is not H − TS = {implied} Ha at {} K; the \
                     record is inconsistent (entropy must be in Hartree per Kelvin)",
                    self.gibbs_correction, self.temperature
                ),
            ));
        }
        self.free_energy().validate()
    }

    /// The same species referred to another standard state, as an ideal gas or
    /// ideal solution: `G` gains `kT ln(c′/c)`, `S` loses `k ln(c′/c)`, `H` is
    /// unchanged.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for an invalid target or record.
    pub fn at_standard_state(&self, target: StandardState) -> Result<Self> {
        self.validate()?;
        target.validate()?;
        let ratio = (target.concentration(self.temperature)
            / self.standard_state.concentration(self.temperature))
        .ln();
        let mut converted = self.clone();
        converted.standard_state = target;
        converted.entropy -= BOLTZMANN_HARTREE_PER_KELVIN * ratio;
        converted.gibbs_correction += kt(self.temperature) * ratio;
        Ok(converted)
    }

    /// The same species with its rotational symmetry number divided back out
    /// of the partition function: `G` loses `kT ln σ`, `S` gains `k ln σ`.
    ///
    /// For a relation that counts symmetry once, through an explicit
    /// reaction-path degeneracy, instead of through each species.
    #[must_use]
    pub fn without_rotational_symmetry(&self) -> Self {
        let log_sigma = f64::from(self.rotational_symmetry_number).ln();
        let mut stripped = self.clone();
        stripped.rotational_symmetry_number = 1;
        stripped.entropy += BOLTZMANN_HARTREE_PER_KELVIN * log_sigma;
        stripped.gibbs_correction -= kt(self.temperature) * log_sigma;
        stripped
    }
}

/// An ideal monatomic gas of structureless particles: translation only.
///
/// `mass` in electron masses, `degeneracy` the internal degeneracy counted in
/// the entropy. The zero of energy is the particle at rest. Used for the bare
/// proton and the Boltzmann electron, where the Sackur–Tetrode entropy is the
/// whole thermochemistry.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a non-positive or non-finite mass,
/// temperature or pressure, or a zero degeneracy.
pub fn ideal_monatomic(
    label: &str,
    mass: f64,
    degeneracy: u32,
    temperature: f64,
    pressure: f64,
) -> Result<State> {
    for (name, value) in [
        ("mass", mass),
        ("temperature", temperature),
        ("pressure", pressure),
    ] {
        if !(value.is_finite() && value > 0.0) {
            return Err(invalid(
                label,
                format!("the {name} must be positive and finite, got {value}"),
            ));
        }
    }
    if degeneracy == 0 {
        return Err(invalid(label, "a degeneracy of zero".into()));
    }
    let kt = kt(temperature);
    // Volume per particle `kT/p`, over the cube of the thermal wavelength
    // `(2π/(m kT))^{1/2}` (ħ = 1).
    let volume = kt / atomic_pressure(pressure);
    let q = (mass * kt / std::f64::consts::TAU).powf(1.5) * volume * f64::from(degeneracy);
    let entropy = BOLTZMANN_HARTREE_PER_KELVIN * (q.ln() + 2.5);
    let enthalpy = 2.5 * kt;
    Ok(State {
        label: label.to_owned(),
        temperature,
        standard_state: StandardState::Gas { pressure },
        electronic_energy: 0.0,
        zero_point_energy: 0.0,
        enthalpy_correction: enthalpy,
        gibbs_correction: enthalpy - temperature * entropy,
        entropy,
        rotational_symmetry_number: 1,
        sources: Vec::new(),
        omitted: Vec::new(),
    })
}

/// `k_B T` in Hartree.
#[must_use]
pub fn kt(temperature: f64) -> f64 {
    BOLTZMANN_HARTREE_PER_KELVIN * temperature
}

/// Pressure in Hartree per Bohr³, from Pascals.
pub(crate) fn atomic_pressure(pascals: f64) -> f64 {
    pascals / (JOULES_PER_HARTREE / METRES_PER_BOHR.powi(3))
}

pub(crate) fn same(a: f64, b: f64) -> bool {
    (a - b).abs() <= CONDITION_TOLERANCE * a.abs().max(b.abs())
}

pub(crate) fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: format!("answers.{field}"),
        message,
    }
}

/// Validate every state and return the one temperature they share.
pub(crate) fn common_temperature<'a>(
    relation: &str,
    states: impl IntoIterator<Item = &'a State>,
) -> Result<f64> {
    let mut temperature: Option<(f64, &str)> = None;
    let mut labels = std::collections::BTreeSet::new();
    for state in states {
        state.validate()?;
        if !labels.insert(state.label.as_str()) {
            return Err(invalid(
                relation,
                format!(
                    "the species {:?} is listed twice; give each participant its own record and \
                     label (a species that enters twice enters with a coefficient)",
                    state.label
                ),
            ));
        }
        match temperature {
            None => temperature = Some((state.temperature, &state.label)),
            Some((t, first)) if !same(t, state.temperature) => {
                return Err(invalid(
                    relation,
                    format!(
                        "{:?} is at {} K and {first:?} at {t} K; a relation needs every record \
                         at one temperature",
                        state.label, state.temperature
                    ),
                ));
            }
            Some(_) => {}
        }
    }
    temperature
        .map(|(t, _)| t)
        .ok_or_else(|| invalid(relation, "no species were given".into()))
}

/// `Σ coefficient × G` with its propagated interval, in Hartree.
pub(crate) fn free_energy_change(
    ctx: &qemicore_common::ctx::Ctx,
    label: &str,
    terms: &[(f64, &State)],
    combination: Combination,
) -> Result<Propagated> {
    let quantities: Vec<Quantity> = terms.iter().map(|(_, s)| s.free_energy()).collect();
    let pairs: Vec<(f64, &Quantity)> = terms
        .iter()
        .map(|(c, _)| *c)
        .zip(quantities.iter())
        .collect();
    linear::run(ctx, label, &pairs, 0.0, combination)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record() -> State {
        State {
            label: "x".into(),
            temperature: 298.15,
            standard_state: StandardState::ATMOSPHERE,
            electronic_energy: -1.0,
            zero_point_energy: 0.01,
            enthalpy_correction: 0.014,
            gibbs_correction: 0.014 - 298.15 * 5e-5,
            entropy: 5e-5,
            rotational_symmetry_number: 2,
            sources: Vec::new(),
            omitted: Vec::new(),
        }
    }

    #[test]
    fn avogadro_is_recovered_from_the_units_module() {
        assert!((AVOGADRO / 6.022_140_76e23 - 1.0).abs() < 1e-11);
    }

    /// The ideal-gas law, from SI constants typed here: one atmosphere at
    /// 298.15 K is 24.465 L/mol, and moving to 1 M costs `RT ln 24.465`.
    #[test]
    fn standard_state_conversion_is_the_ideal_gas_law() {
        let r: f64 = 1.380_649e-23 * 6.022_140_76e23;
        let litres_per_mole = r * 298.15 / 101_325.0 * 1000.0;
        assert!((litres_per_mole - 24.465).abs() < 1e-3);
        let c = StandardState::ATMOSPHERE.concentration(298.15);
        assert!((c * litres_per_mole - 1.0).abs() < 1e-9);

        let gas = record();
        let molar = gas.at_standard_state(StandardState::MOLAR).unwrap();
        let shift_kcal = (molar.gibbs() - gas.gibbs()) * 627.509_474_063_1;
        let expected = r * 298.15 * litres_per_mole.ln() / 4184.0;
        assert!((expected - 1.894).abs() < 1e-3);
        assert!((shift_kcal - expected).abs() < 1e-8);
        // Enthalpy is untouched and the record stays consistent.
        assert_eq!(molar.enthalpy().to_bits(), gas.enthalpy().to_bits());
        molar.validate().unwrap();
        // And back again is the identity.
        let back = molar.at_standard_state(StandardState::ATMOSPHERE).unwrap();
        assert!((back.gibbs() - gas.gibbs()).abs() < 1e-15);
        // One bar against one atmosphere: RT ln(1.01325).
        let bar = gas.at_standard_state(StandardState::BAR).unwrap();
        let expected = r * 298.15 * (100_000.0_f64 / 101_325.0).ln() / 4184.0;
        assert!(((bar.gibbs() - gas.gibbs()) * 627.509_474_063_1 - expected).abs() < 1e-9);
    }

    #[test]
    fn stripping_the_symmetry_number_moves_g_by_kt_ln_sigma() {
        let state = record();
        let stripped = state.without_rotational_symmetry();
        let expected = kt(298.15) * 2.0_f64.ln();
        assert!((state.gibbs() - stripped.gibbs() - expected).abs() < 1e-15);
        assert_eq!(stripped.rotational_symmetry_number, 1);
        stripped.validate().unwrap();
    }

    #[test]
    fn malformed_records_are_refused() {
        record().validate().unwrap();
        for break_it in [
            (|s: &mut State| s.temperature = 0.0) as fn(&mut State),
            |s| s.temperature = f64::NAN,
            |s| s.standard_state = StandardState::Gas { pressure: 0.0 },
            |s| s.standard_state = StandardState::Solution { molarity: -1.0 },
            |s| s.electronic_energy = f64::INFINITY,
            |s| s.rotational_symmetry_number = 0,
            // An entropy in cal/(mol·K) where Hartree/K belongs.
            |s| s.entropy = 31.2,
        ] {
            let mut state = record();
            break_it(&mut state);
            assert!(state.validate().is_err());
        }
        assert!(
            record()
                .at_standard_state(StandardState::Solution { molarity: 0.0 })
                .is_err()
        );
        assert!(ideal_monatomic("p", 0.0, 1, 298.15, 1e5).is_err());
        assert!(ideal_monatomic("p", 1.0, 0, 298.15, 1e5).is_err());
        assert!(ideal_monatomic("p", 1.0, 1, -1.0, 1e5).is_err());
    }

    #[test]
    fn one_temperature_and_one_record_per_species() {
        let a = record();
        let mut b = record();
        assert!(common_temperature("r", [&a, &b]).is_err());
        b.label = "y".into();
        assert!((common_temperature("r", [&a, &b]).unwrap() - 298.15).abs() < 1e-12);
        b.temperature = 300.0;
        b.gibbs_correction = b.enthalpy_correction - 300.0 * b.entropy;
        assert!(common_temperature("r", [&a, &b]).is_err());
        assert!(common_temperature("r", std::iter::empty()).is_err());
    }
}
