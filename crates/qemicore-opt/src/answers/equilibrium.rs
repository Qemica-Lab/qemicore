//! Equilibrium constants, their temperature dependence, and populations.
//!
//! For `Σ νᵢ Xᵢ = 0` (products positive, reactants negative) with every
//! species' free energy at one temperature:
//!
//! ```text
//! ΔG° = Σ νᵢ Gᵢ°        K = exp(−ΔG°/k_BT)
//! ```
//!
//! # Which constant, in which units
//!
//! `K` as written is the thermodynamic constant: dimensionless, in activities
//! relative to **each species' own standard state as its record states it**. It
//! means nothing without those, so the result repeats them. Two conventional
//! forms are derived from it and nothing else:
//!
//! - `K_c = K · Π (cᵢ°)^{νᵢ}`, in `(mol/L)^{Δν}`, with `cᵢ°` the standard
//!   concentration of each record — `p/RT` for a gas. Always defined.
//! - `K_p = K · Π (pᵢ°/bar)^{νᵢ}`, in `bar^{Δn}`, defined only when every
//!   species is a gas.
//!
//! `Δν = Σ νᵢ`; for an all-gas reaction it is `Δn` and the two are related by
//! the familiar `K_p = K_c (RT)^{Δn}`, which a test checks from SI constants.
//!
//! # Temperature dependence
//!
//! The van 't Hoff relation `d ln K/dT = ΔH°/k_BT²` is reported as a slope, and
//! [`van_t_hoff`] integrates it to another temperature **assuming `ΔH°` does not
//! change** — an extrapolation, labelled as one, good over tens of Kelvin. The
//! honest route to another temperature is new records there.
//!
//! # Populations
//!
//! Conformers or isomers of one species are the special case where every
//! "reaction" is an interconversion: `pᵢ = gᵢ e^{−Gᵢ/k_BT} / Σⱼ gⱼ e^{−Gⱼ/k_BT}`
//! with degeneracies `gᵢ` (the number of equivalent, distinguishable copies a
//! record stands for). A population rises with some energies and falls with
//! others, which may share an error source with it, so it is not monotone in
//! the sources and its interval comes from the first-order route
//! ([`qemicore_uq::propagate::delta`]) with the analytic gradient
//! `∂pᵢ/∂Gⱼ = −pᵢ(δᵢⱼ − pⱼ)/k_BT`. Every second derivative of a population is
//! bounded in magnitude by `1/(4 (k_BT)²)` — each is a product of populations
//! such as `pᵢpⱼ(1 − 2pⱼ)`, and `pᵢpⱼ ≤ ¼` — so the reported remainder is a
//! bound.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::Combination;
use qemicore_common::units::STANDARD_PRESSURE_PASCAL;
use qemicore_common::{QError, Result};
use qemicore_uq::propagate::{Propagated, Quantity, delta, monotone};

use super::{StandardState, State, common_temperature, free_energy_change, invalid, kt};

/// Bound on every `|∂²pᵢ/∂Gⱼ∂Gₖ|` of a Boltzmann population, in units of
/// `1/(k_BT)²`.
pub const CURVATURE_BOUND: f64 = 0.25;

/// One species of a reaction with its stoichiometric coefficient.
#[derive(Debug, Clone, Copy)]
pub struct Participant<'a> {
    /// `ν`: positive for a product, negative for a reactant, never zero.
    pub coefficient: i32,
    /// The species' record.
    pub state: &'a State,
}

/// A reaction and the rule for combining its error sources.
#[derive(Debug, Clone, Copy)]
pub struct Input<'a> {
    /// Every species, each once.
    pub participants: &'a [Participant<'a>],
    /// Rule combining distinct error sources.
    pub combination: Combination,
}

/// An equilibrium constant in its three conventional forms.
#[derive(Debug, Clone, PartialEq)]
pub struct Equilibrium {
    /// Temperature, Kelvin.
    pub temperature: f64,
    /// `ΔG°` at the species' own standard states, Hartree, with its interval.
    /// The energy an equilibrium target resolves to.
    pub free_energy: Propagated,
    /// `ΔH°`, Hartree.
    pub enthalpy: f64,
    /// `ΔS°` at the species' own standard states, Hartree per Kelvin.
    pub entropy: f64,
    /// The thermodynamic constant `K`, dimensionless.
    pub constant: Propagated,
    /// `K_c` in `(mol/L)^{Δν}`.
    pub concentration_constant: Propagated,
    /// `Δν = Σ νᵢ`, the exponent of `K_c`'s unit.
    pub delta_nu: i32,
    /// `K_p` in `bar^{Δn}`; `None` unless every species is a gas.
    pub pressure_constant: Option<Propagated>,
    /// `d ln K/dT = ΔH°/k_BT²`, per Kelvin.
    pub van_t_hoff_slope: f64,
    /// Each species' label, coefficient and the standard state `K` refers it to.
    pub standard_states: Vec<(String, i32, StandardState)>,
}

/// The equilibrium constant of `input`.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a reaction without both a reactant and
/// a product, a zero coefficient, a species listed twice, records at different
/// temperatures or a malformed record; [`QError::Numeric`] when a constant
/// overflows; and propagates cancellation.
pub fn run(ctx: &Ctx, input: &Input<'_>) -> Result<Equilibrium> {
    ctx.check_cancelled()?;
    let participants = input.participants;
    if participants.iter().any(|p| p.coefficient == 0) {
        return Err(invalid(
            "equilibrium",
            "a stoichiometric coefficient of zero; leave the species out".into(),
        ));
    }
    if !(participants.iter().any(|p| p.coefficient < 0)
        && participants.iter().any(|p| p.coefficient > 0))
    {
        return Err(invalid(
            "equilibrium",
            "a reaction needs a reactant (negative coefficient) and a product (positive)".into(),
        ));
    }
    let temperature = common_temperature("equilibrium", participants.iter().map(|p| p.state))?;
    let kt = kt(temperature);

    let terms: Vec<(f64, &State)> = participants
        .iter()
        .map(|p| (f64::from(p.coefficient), p.state))
        .collect();
    let free_energy = free_energy_change(ctx, "ΔG°", &terms, input.combination)?;
    let weighted =
        |of: fn(&State) -> f64| -> f64 { terms.iter().map(|(nu, s)| nu * of(s)).sum::<f64>() };
    let enthalpy = weighted(State::enthalpy);
    let entropy = weighted(|s| s.entropy);

    // ln Π (cᵢ°)^{νᵢ} and ln Π (pᵢ°/bar)^{νᵢ}.
    let mut log_concentration = 0.0;
    let mut log_pressure = Some(0.0);
    for (nu, state) in &terms {
        log_concentration += nu * state.standard_state.concentration(temperature).ln();
        log_pressure = match (log_pressure, state.standard_state) {
            (Some(sum), StandardState::Gas { pressure }) => {
                Some(sum + nu * (pressure / STANDARD_PRESSURE_PASCAL).ln())
            }
            _ => None,
        };
    }
    let constant = monotone::boltzmann(ctx, "K", &free_energy, kt, 1.0)?;
    let concentration_constant =
        monotone::boltzmann(ctx, "K_c", &free_energy, kt, log_concentration.exp())?;
    let pressure_constant = log_pressure
        .map(|log| monotone::boltzmann(ctx, "K_p", &free_energy, kt, log.exp()))
        .transpose()?;

    Ok(Equilibrium {
        temperature,
        free_energy,
        enthalpy,
        entropy,
        constant,
        concentration_constant,
        delta_nu: participants.iter().map(|p| p.coefficient).sum(),
        pressure_constant,
        van_t_hoff_slope: enthalpy / (kt * temperature),
        standard_states: participants
            .iter()
            .map(|p| (p.state.label.clone(), p.coefficient, p.state.standard_state))
            .collect(),
    })
}

/// The thermodynamic constant extrapolated to `temperature` by the integrated
/// van 't Hoff relation with `ΔH°` held at its value at the records'
/// temperature: `ln K₂ = ln K₁ − (ΔH°/k_B)(1/T₂ − 1/T₁)`.
///
/// An extrapolation: it ignores the heat-capacity change of the reaction, and
/// carries no interval for that reason.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a non-positive or non-finite
/// temperature and [`QError::Numeric`] when the result is not finite.
pub fn van_t_hoff(equilibrium: &Equilibrium, temperature: f64) -> Result<f64> {
    if !(temperature.is_finite() && temperature > 0.0) {
        return Err(invalid(
            "equilibrium.van_t_hoff",
            format!("the temperature must be positive and finite, got {temperature} K"),
        ));
    }
    let exponent =
        -equilibrium.enthalpy / kt(1.0) * (temperature.recip() - equilibrium.temperature.recip());
    let extrapolated = equilibrium.constant.value * exponent.exp();
    if extrapolated.is_finite() {
        Ok(extrapolated)
    } else {
        Err(QError::Numeric {
            operation: "answers.equilibrium.van_t_hoff".into(),
            message: format!("the extrapolated constant is {extrapolated}"),
        })
    }
}

/// One conformer or isomer of a species.
#[derive(Debug, Clone, PartialEq)]
pub struct Conformer {
    /// Its free energy in Hartree, with error sources. The label names it.
    pub free_energy: Quantity,
    /// Number of equivalent, distinguishable copies this record stands for.
    pub degeneracy: u32,
}

/// A Boltzmann population with its first-order interval.
#[derive(Debug, Clone, PartialEq)]
pub struct Population {
    /// The conformer's label.
    pub label: String,
    /// Its fraction of the ensemble, with a first-order interval and a bound
    /// on the second-order remainder. The interval is not clipped to `[0, 1]`.
    pub fraction: Propagated,
}

/// Boltzmann populations of `conformers` at `temperature`.
///
/// All free energies must refer to the same standard state; only their
/// differences enter.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for no conformers, a zero degeneracy, a
/// duplicated label, a malformed free energy or a non-positive temperature;
/// [`QError::Unsupported`] past [`delta::MAX_INPUTS`] conformers; and
/// propagates cancellation.
pub fn populations(
    ctx: &Ctx,
    conformers: &[Conformer],
    temperature: f64,
    combination: Combination,
) -> Result<Vec<Population>> {
    ctx.check_cancelled()?;
    if !(temperature.is_finite() && temperature > 0.0) {
        return Err(invalid(
            "populations",
            format!("the temperature must be positive and finite, got {temperature} K"),
        ));
    }
    if conformers.is_empty() {
        return Err(invalid("populations", "no conformers were given".into()));
    }
    let mut labels = std::collections::BTreeSet::new();
    for conformer in conformers {
        conformer.free_energy.validate()?;
        if conformer.degeneracy == 0 {
            return Err(invalid(
                "populations",
                format!("{:?} has a degeneracy of zero", conformer.free_energy.label),
            ));
        }
        if !labels.insert(conformer.free_energy.label.as_str()) {
            return Err(invalid(
                "populations",
                format!(
                    "the conformer {:?} is listed twice",
                    conformer.free_energy.label
                ),
            ));
        }
    }
    let kt = kt(temperature);
    let degeneracies: Vec<f64> = conformers.iter().map(|c| f64::from(c.degeneracy)).collect();
    // Weights relative to the lowest free energy in the point, so no
    // exponential overflows however negative the absolute energies are.
    let weights = |energies: &[f64]| -> Vec<f64> {
        let lowest = energies.iter().copied().fold(f64::INFINITY, f64::min);
        let unnormalized: Vec<f64> = energies
            .iter()
            .zip(&degeneracies)
            .map(|(e, g)| g * (-(e - lowest) / kt).exp())
            .collect();
        let total: f64 = unnormalized.iter().sum();
        unnormalized.iter().map(|w| w / total).collect()
    };
    let centre: Vec<f64> = conformers.iter().map(|c| c.free_energy.value).collect();
    let fractions = weights(&centre);
    let inputs: Vec<&Quantity> = conformers.iter().map(|c| &c.free_energy).collect();

    let mut result = Vec::with_capacity(conformers.len());
    for (at, conformer) in conformers.iter().enumerate() {
        ctx.check_cancelled()?;
        let gradient: Vec<f64> = fractions
            .iter()
            .enumerate()
            .map(|(other, p)| {
                let identity = f64::from(u8::from(other == at));
                -fractions[at] * (identity - p) / kt
            })
            .collect();
        let function = |energies: &[f64]| weights(energies)[at];
        let relation = delta::Relation {
            function: &function,
            gradient: Some(&gradient),
            curvature_bound: Some(CURVATURE_BOUND / (kt * kt)),
        };
        let label = conformer.free_energy.label.clone();
        let fraction = delta::run(ctx, &label, &inputs, &relation, combination)?;
        result.push(Population { label, fraction });
    }
    Ok(result)
}
