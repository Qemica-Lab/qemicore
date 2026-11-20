//! Rate constants by canonical transition-state theory.
//!
//! ```text
//! k(T) = κ(T) · σ · (k_BT/h) · (c°)^{1−m} · exp(−ΔG‡(T)/k_BT)
//! ```
//!
//! from the free energies of the reactants and of the saddle between them and
//! the products, all at one temperature and one standard state. Each factor is
//! reported separately on the [`Rate`], because each is a place a rate goes
//! wrong by a constant factor and still looks like a rate.
//!
//! # The standard-state factor, stated
//!
//! `ΔG‡` is a standard free energy, and for a bimolecular step its value
//! depends on the standard state by `k_BT ln c°`. The factor `(c°)^{1−m}`
//! cancels that dependence and gives the rate constant its units: `s⁻¹` for
//! `m = 1`, `M⁻¹ s⁻¹` for `m = 2`, `M⁻² s⁻¹` for `m = 3`. `c°` is the standard concentration of the
//! records as supplied — `p/RT` for an ideal gas, `0.0403 M` at one bar and
//! 298.15 K — so a one-bar free energy is never silently treated as a one-molar
//! one; the conversion appears as [`Rate::standard_state_factor`], `24.8 M⁻¹`
//! there. [`Rate::cm3_per_molecule_second`] offers the gas-kinetics unit.
//!
//! # Symmetry is counted once
//!
//! The reaction-path degeneracy can enter in two ways, and using both is the
//! classic factor-of-`σ` error. [`Symmetry`] makes the caller choose:
//!
//! - [`Symmetry::InPartitionFunctions`]: the rotational symmetry numbers are
//!   already inside each record's entropy, as [`crate::thermo`] puts them, and
//!   `σ = 1` here. The rate then carries the ratio of the reactants' symmetry
//!   numbers to the saddle's.
//! - [`Symmetry::PathDegeneracy`]: the caller supplies `σ`; the rotational
//!   symmetry number recorded on every state is divided back out of its free
//!   energy first, so `σ` is the only place symmetry enters.
//!
//! Which is right for a given reaction — chiral saddles and the like — is not
//! decided here. What is guaranteed is that nothing is counted twice.
//!
//! # Tunnelling and the saddle's imaginary mode
//!
//! The imaginary wavenumber is a required input even without a tunnelling
//! correction, because it is the evidence that the structure is a first-order
//! saddle: a real (non-negative) value is refused. The Eckart correction
//! ([`super::tunnelling`]) additionally needs the products, for the reverse
//! barrier; both barriers are zero-point-corrected. The interval on
//! [`Rate::constant`] is the barrier's interval carried through the
//! exponential with `κ` held fixed. [`super::transmission`] carries `κ`'s own
//! dependence — on the imaginary wavenumber's error sources and, for Eckart, on
//! the barrier heights' — into a second interval beside this one.
//!
//! # Arrhenius and Eyring parameters
//!
//! `ΔH‡` and `ΔS‡` are differences of the records. The activation energy is
//! `E_a = −R d ln k / d(1/T)`, which for the expression above is, by the
//! Gibbs–Helmholtz relation,
//!
//! ```text
//! E_a = ΔH‡ + k_BT + (m−1)·k_BT·[gas standard state] + k_BT² d ln κ/dT
//! ```
//!
//! — the familiar `ΔH‡ + m·RT` for a gas-phase rate constant in concentration
//! units — and `A = k·exp(E_a/k_BT)`. The tunnelling term is analytic for
//! Wigner and a central difference in temperature for Eckart, at the stated
//! [`TUNNELLING_TEMPERATURE_STEP`]. The analytic route assumes the records' `H`
//! and `G` belong to one partition function; [`arrhenius_from_scan`] makes no
//! such assumption and fits rate constants computed at several temperatures.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::Combination;
use qemicore_common::{QError, Result};
use qemicore_uq::propagate::{Propagated, monotone};

use super::tunnelling::{self, Correction, Model};
use super::{
    AVOGADRO, SECONDS_PER_ATOMIC_TIME, StandardState, State, Warning, common_temperature,
    free_energy_change, invalid, kt, same,
};

/// Relative temperature step of the central difference that gives the Eckart
/// correction's contribution to the activation energy.
pub const TUNNELLING_TEMPERATURE_STEP: f64 = 1e-4;

/// Cubic centimetres in a litre. Exact.
const CM3_PER_LITRE: f64 = 1000.0;

/// How the reaction-path degeneracy enters. See the module documentation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Symmetry {
    /// Rotational symmetry numbers are inside the records' entropies; no
    /// further factor is applied.
    InPartitionFunctions,
    /// This reaction-path degeneracy multiplies the rate, and every record's
    /// rotational symmetry number is divided out of its free energy first.
    PathDegeneracy(f64),
}

/// Which tunnelling correction multiplies the rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tunnelling {
    /// None: `κ = 1`.
    None,
    /// Wigner.
    Wigner,
    /// Eckart, fitted to the zero-point-corrected forward and reverse barriers.
    /// Needs the products.
    Eckart,
}

/// Units of a rate constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Units {
    /// `s⁻¹`, unimolecular.
    PerSecond,
    /// `L mol⁻¹ s⁻¹`, bimolecular.
    PerMolarPerSecond,
    /// `L² mol⁻² s⁻¹`, termolecular.
    PerMolarSquaredPerSecond,
}

/// Everything a rate constant is computed from.
#[derive(Debug, Clone, Copy)]
pub struct Input<'a> {
    /// The reactants, one record per molecule: two records for `A + B`, and
    /// two — with distinct labels — for `A + A`.
    pub reactants: &'a [State],
    /// The saddle.
    pub saddle: &'a State,
    /// The products, needed only for the Eckart correction's reverse barrier.
    pub products: Option<&'a [State]>,
    /// The molecularity the caller intends. Must equal the number of reactant
    /// records; stated separately so a missing record is a refusal and not a
    /// unimolecular rate.
    pub molecularity: usize,
    /// The saddle's imaginary wavenumber in cm⁻¹: negative, by this engine's
    /// convention.
    pub imaginary_wavenumber: f64,
    /// How symmetry is counted.
    pub symmetry: Symmetry,
    /// The tunnelling correction.
    pub tunnelling: Tunnelling,
    /// Rule combining distinct error sources.
    pub combination: Combination,
}

/// How a temperature derivative of the transmission coefficient was obtained.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Derivative {
    /// There is no correction; the term is zero.
    NotApplied,
    /// In closed form.
    Analytic,
    /// A central difference at this relative temperature step.
    CentralDifference {
        /// The relative step.
        relative_step: f64,
    },
}

/// Arrhenius parameters at one temperature.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Arrhenius {
    /// `E_a = −R d ln k/d(1/T)`, Hartree per molecule.
    pub activation_energy: f64,
    /// `A = k exp(E_a/k_BT)`, in the rate constant's units.
    pub prefactor: f64,
    /// The part of `E_a` that comes from `κ(T)`, Hartree.
    pub tunnelling_term: f64,
    /// How that part was differentiated.
    pub tunnelling_derivative: Derivative,
}

/// A transition-state-theory rate constant with everything it was built from.
#[derive(Debug, Clone, PartialEq)]
pub struct Rate {
    /// Temperature, Kelvin.
    pub temperature: f64,
    /// Molecularity `m`.
    pub molecularity: usize,
    /// Units of [`Rate::constant`].
    pub units: Units,
    /// The rate constant with its propagated interval.
    pub constant: Propagated,
    /// `ΔG‡` at the stated standard state, after the symmetry treatment,
    /// Hartree, with its interval. The energy a rate target resolves to.
    pub free_energy_of_activation: Propagated,
    /// `ΔH‡`, Hartree.
    pub enthalpy_of_activation: f64,
    /// `ΔS‡` at the stated standard state, Hartree per Kelvin.
    pub entropy_of_activation: f64,
    /// Zero-point-corrected barrier from the reactants, Hartree.
    pub forward_barrier: f64,
    /// Zero-point-corrected barrier from the products, when they were given.
    pub reverse_barrier: Option<f64>,
    /// `k_BT/h`, s⁻¹.
    pub frequency_factor: f64,
    /// The standard state `ΔG‡` and `ΔS‡` are referred to.
    pub standard_state: StandardState,
    /// Its concentration `c°`, mol/L.
    pub standard_concentration: f64,
    /// `(c°)^{1−m}`, in `(mol/L)^{1−m}`: one for a unimolecular step.
    pub standard_state_factor: f64,
    /// How symmetry was counted.
    pub symmetry: Symmetry,
    /// The reaction-path degeneracy `σ` that multiplied the rate.
    pub path_degeneracy: f64,
    /// The transmission coefficient and its validity.
    pub tunnelling: Correction,
    /// Arrhenius parameters at this temperature.
    pub arrhenius: Arrhenius,
    /// Validity statements, the tunnelling correction's among them.
    pub warnings: Vec<Warning>,
}

impl Rate {
    /// A bimolecular rate constant in `cm³ molecule⁻¹ s⁻¹`, as
    /// `(lower, value, upper)`.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for a unimolecular rate, which has no
    /// such unit.
    pub fn cm3_per_molecule_second(&self) -> Result<(f64, f64, f64)> {
        if self.units != Units::PerMolarPerSecond {
            return Err(invalid(
                "tst.units",
                format!(
                    "cm³ molecule⁻¹ s⁻¹ is a bimolecular unit; this rate constant is of \
                     molecularity {}",
                    self.molecularity
                ),
            ));
        }
        let factor = CM3_PER_LITRE / AVOGADRO;
        Ok((
            self.constant.lower() * factor,
            self.constant.value * factor,
            self.constant.upper() * factor,
        ))
    }
}

/// The transition-state-theory rate constant of `input`.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a molecularity that is zero or does
/// not match the reactant records, records at different temperatures or
/// standard states, a malformed or duplicated record, an imaginary wavenumber
/// that is not negative, a non-positive path degeneracy, an Eckart correction
/// without products or with a barrier that is not above both asymptotes;
/// [`QError::Unsupported`] for a molecularity above three; [`QError::Numeric`]
/// when the rate or the tunnelling average is not finite; and propagates
/// cancellation.
pub fn run(ctx: &Ctx, input: &Input<'_>) -> Result<Rate> {
    ctx.check_cancelled()?;
    let (units, temperature, standard_state) = conditions(input)?;
    let (path_degeneracy, saddle, reactants) = counted_once(input)?;

    let mut terms: Vec<(f64, &State)> = vec![(1.0, &saddle)];
    terms.extend(reactants.iter().map(|r| (-1.0, r)));
    let barrier = free_energy_change(ctx, "ΔG‡", &terms, input.combination)?;
    let sum = |of: fn(&State) -> f64, states: &[State]| states.iter().map(of).sum::<f64>();
    let enthalpy = saddle.enthalpy() - sum(State::enthalpy, &reactants);
    let entropy = saddle.entropy - sum(|s| s.entropy, &reactants);
    let forward_barrier = saddle.zero_point_level() - sum(State::zero_point_level, &reactants);

    let reverse_barrier = reverse_barrier(input, &saddle, temperature)?;
    let model = tunnelling_model(input, forward_barrier, reverse_barrier)?;
    let correction = tunnelling::run(ctx, model, temperature)?;

    let kt = kt(temperature);
    let frequency_factor = kt / std::f64::consts::TAU / SECONDS_PER_ATOMIC_TIME;
    let standard_concentration = standard_state.concentration(temperature);
    let standard_state_factor = match input.molecularity {
        2 => standard_concentration.recip(),
        3 => standard_concentration.powi(2).recip(),
        _ => 1.0,
    };
    let prefactor = correction.kappa * path_degeneracy * frequency_factor * standard_state_factor;
    let constant = monotone::boltzmann(ctx, "k", &barrier, kt, prefactor)?;
    if constant.value <= 0.0 {
        return Err(QError::Numeric {
            operation: "answers.tst".into(),
            message: format!(
                "the rate constant underflowed: ΔG‡/kT = {}",
                barrier.value / kt
            ),
        });
    }

    let (tunnelling_term, tunnelling_derivative) =
        tunnelling_activation(ctx, model, &correction, temperature)?;
    // d ln (c°)^{1−m} / dT is (m−1)/T for an ideal gas at fixed pressure and
    // zero at fixed concentration.
    let gas = matches!(standard_state, StandardState::Gas { .. });
    let concentration_term = match input.molecularity {
        2 if gas => kt,
        3 if gas => 2.0 * kt,
        _ => 0.0,
    };
    let activation_energy = enthalpy + kt + concentration_term + tunnelling_term;
    let arrhenius = Arrhenius {
        activation_energy,
        prefactor: constant.value * (activation_energy / kt).exp(),
        tunnelling_term,
        tunnelling_derivative,
    };

    Ok(Rate {
        temperature,
        molecularity: input.molecularity,
        units,
        constant,
        free_energy_of_activation: barrier,
        enthalpy_of_activation: enthalpy,
        entropy_of_activation: entropy,
        forward_barrier,
        reverse_barrier,
        frequency_factor,
        standard_state,
        standard_concentration,
        standard_state_factor,
        symmetry: input.symmetry,
        path_degeneracy,
        warnings: correction.warnings.clone(),
        tunnelling: correction,
        arrhenius,
    })
}

/// The rate constant's units, and the one temperature and standard state the
/// reactants and the saddle share.
fn conditions(input: &Input<'_>) -> Result<(Units, f64, StandardState)> {
    let units = match input.molecularity {
        1 => Units::PerSecond,
        2 => Units::PerMolarPerSecond,
        3 => Units::PerMolarSquaredPerSecond,
        0 => return Err(invalid("tst.molecularity", "a molecularity of zero".into())),
        m => {
            return Err(QError::Unsupported {
                what: format!("a transition-state-theory rate of molecularity {m}"),
                hint: Some(
                    "unimolecular, bimolecular and termolecular elementary steps are supported"
                        .into(),
                ),
            });
        }
    };
    if input.reactants.len() != input.molecularity {
        return Err(invalid(
            "tst.molecularity",
            format!(
                "the molecularity is stated as {} and {} reactant record(s) were given; a \
                 step needs one record per reacting molecule",
                input.molecularity,
                input.reactants.len()
            ),
        ));
    }
    let temperature = common_temperature(
        "tst",
        input.reactants.iter().chain(std::iter::once(input.saddle)),
    )?;
    let standard_state = input.saddle.standard_state;
    if let Some(other) = input
        .reactants
        .iter()
        .find(|r| !r.standard_state.matches(&standard_state))
    {
        return Err(invalid(
            "tst.standard_state",
            format!(
                "{:?} is referred to {} and the saddle to {}; convert the records to one \
                 standard state first (State::at_standard_state)",
                other.label,
                other.standard_state.describe(),
                standard_state.describe()
            ),
        ));
    }
    Ok((units, temperature, standard_state))
}

/// The reaction-path degeneracy, and the saddle and reactants with symmetry
/// left in or divided out so that it is counted exactly once.
fn counted_once(input: &Input<'_>) -> Result<(f64, State, Vec<State>)> {
    let (path_degeneracy, strip) = match input.symmetry {
        Symmetry::InPartitionFunctions => (1.0, false),
        Symmetry::PathDegeneracy(sigma) if sigma.is_finite() && sigma > 0.0 => (sigma, true),
        Symmetry::PathDegeneracy(sigma) => {
            return Err(invalid(
                "tst.symmetry",
                format!("the reaction-path degeneracy must be positive and finite, got {sigma}"),
            ));
        }
    };
    let counted = |state: &State| {
        if strip {
            state.without_rotational_symmetry()
        } else {
            state.clone()
        }
    };
    Ok((
        path_degeneracy,
        counted(input.saddle),
        input.reactants.iter().map(counted).collect(),
    ))
}

/// The zero-point-corrected barrier from the products, when they were given.
fn reverse_barrier(input: &Input<'_>, saddle: &State, temperature: f64) -> Result<Option<f64>> {
    let Some(products) = input.products else {
        return Ok(None);
    };
    let product_temperature = common_temperature("tst.products", products)?;
    if !same(product_temperature, temperature) {
        return Err(invalid(
            "tst.products",
            format!(
                "the products are at {product_temperature} K and the reactants at \
                 {temperature} K"
            ),
        ));
    }
    let level: f64 = products.iter().map(State::zero_point_level).sum();
    Ok(Some(saddle.zero_point_level() - level))
}

/// The tunnelling model the input asks for, with the saddle's imaginary mode
/// checked whether or not a correction uses it.
fn tunnelling_model(input: &Input<'_>, forward: f64, reverse: Option<f64>) -> Result<Model> {
    let imaginary_wavenumber = input.imaginary_wavenumber;
    if !(imaginary_wavenumber.is_finite() && imaginary_wavenumber < 0.0) {
        return Err(invalid(
            "tst.imaginary_wavenumber",
            format!(
                "the saddle's reaction coordinate must have an imaginary wavenumber, which this \
                 engine writes as a negative number of cm⁻¹; got {imaginary_wavenumber}. A \
                 structure without one is not a transition state"
            ),
        ));
    }
    Ok(match input.tunnelling {
        Tunnelling::None => Model::None,
        Tunnelling::Wigner => Model::Wigner {
            imaginary_wavenumber,
        },
        Tunnelling::Eckart => Model::Eckart {
            imaginary_wavenumber,
            forward_barrier: forward,
            reverse_barrier: reverse.ok_or_else(|| {
                invalid(
                    "tst.products",
                    "the Eckart correction is fitted to the forward and the reverse barrier and \
                     needs the products' records"
                        .into(),
                )
            })?,
        },
    })
}

/// `k_BT² d ln κ/dT`, the transmission coefficient's part of `E_a`.
fn tunnelling_activation(
    ctx: &Ctx,
    model: Model,
    correction: &Correction,
    temperature: f64,
) -> Result<(f64, Derivative)> {
    let kt = kt(temperature);
    Ok(match model {
        Model::None => (0.0, Derivative::NotApplied),
        Model::Wigner { .. } => {
            // κ = 1 + u²/24 with u ∝ 1/T: dκ/dT = −2(κ−1)/T.
            let excess = correction.kappa - 1.0;
            (-2.0 * kt * excess / correction.kappa, Derivative::Analytic)
        }
        Model::Eckart { .. } => {
            let step = TUNNELLING_TEMPERATURE_STEP;
            let above = tunnelling::run(ctx, model, temperature * (1.0 + step))?;
            let below = tunnelling::run(ctx, model, temperature * (1.0 - step))?;
            (
                kt * (above.kappa.ln() - below.kappa.ln()) / (2.0 * step),
                Derivative::CentralDifference {
                    relative_step: step,
                },
            )
        }
    })
}

/// A two-point Arrhenius fit over one temperature interval of a scan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArrheniusSegment {
    /// Lower temperature of the interval, Kelvin.
    pub lower_temperature: f64,
    /// Upper temperature of the interval, Kelvin.
    pub upper_temperature: f64,
    /// `E_a` over the interval, Hartree per molecule.
    pub activation_energy: f64,
    /// `A` over the interval, in the rate constants' units.
    pub prefactor: f64,
}

/// Arrhenius parameters from rate constants at several temperatures.
///
/// `points` are `(temperature in Kelvin, rate constant)`, strictly ascending in
/// temperature. Each adjacent pair gives the exact two-point fit
/// `E_a = −k_B Δ ln k / Δ(1/T)` and `A = k exp(E_a/k_BT)` over that interval:
/// a finite difference whose step is the spacing the caller chose, reported
/// with each segment rather than hidden.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for fewer than two points, a non-positive
/// or non-finite temperature or rate constant, or temperatures not strictly
/// ascending.
pub fn arrhenius_from_scan(points: &[(f64, f64)]) -> Result<Vec<ArrheniusSegment>> {
    if points.len() < 2 {
        return Err(invalid(
            "tst.scan",
            "an Arrhenius fit needs rate constants at two temperatures or more".into(),
        ));
    }
    if points
        .iter()
        .any(|(t, k)| !(t.is_finite() && *t > 0.0 && k.is_finite() && *k > 0.0))
    {
        return Err(invalid(
            "tst.scan",
            "temperatures and rate constants must be positive and finite".into(),
        ));
    }
    points
        .windows(2)
        .map(|pair| {
            let ((t1, k1), (t2, k2)) = (pair[0], pair[1]);
            if t2 <= t1 {
                return Err(invalid(
                    "tst.scan",
                    format!("temperatures must ascend strictly; {t2} K follows {t1} K"),
                ));
            }
            let activation_energy =
                -super::kt(1.0) * (k2.ln() - k1.ln()) / (t2.recip() - t1.recip());
            Ok(ArrheniusSegment {
                lower_temperature: t1,
                upper_temperature: t2,
                activation_energy,
                prefactor: k1 * (activation_energy / kt(t1)).exp(),
            })
        })
        .collect()
}
