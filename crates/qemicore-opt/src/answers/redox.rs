//! Reduction potentials from a thermodynamic cycle through the gas phase.
//!
//! ```text
//! Ox(aq) + n e⁻ → Red(aq)      E°_abs = −ΔG°_red / (nF)      E° = E°_abs − E°_ref
//! ```
//!
//! with both species at one mole per litre ([`super::solution`]). In atomic
//! units `F` is the elementary charge per particle, so a free energy in Hartree
//! over `n` is a potential in Hartree per elementary charge, and the volt
//! conversion is the one the units module holds for the electronvolt.
//!
//! # The reference electrode is an input, not a default
//!
//! A computed half-reaction gives an *absolute* potential. Comparison with
//! experiment needs the absolute potential of the reference electrode, and for
//! the standard hydrogen electrode the proposed values lie between about 4.0
//! and 4.5 V — 4.28 V and 4.44 V being the two most used — depending on the
//! proton's solvation free energy and on whether a surface potential is
//! included: some hundreds of millivolts on every potential. So [`Reference`]
//! is a required input carrying its own error
//! sources and its own convention, and the result names it.
//!
//! # The electron's convention, stated and checked
//!
//! `ΔG°_red` contains the free energy of `n` electrons, which is a convention:
//!
//! - [`ElectronConvention::Ion`]: the electron has no heat capacity or
//!   entropy; its free energy is zero at every temperature.
//! - [`ElectronConvention::Boltzmann`]: an ideal gas of spin-½ particles at one
//!   bar under Boltzmann statistics, `H = 5/2 k_BT` and Sackur–Tetrode entropy
//!   with degeneracy two.
//! - [`ElectronConvention::FermiDirac`]: the same gas under Fermi–Dirac
//!   statistics, which is what an electron gas at one bar and room temperature
//!   needs — its thermal wavelength is comparable to its spacing. Enthalpy and
//!   free energy are relative to the gas at zero Kelvin and one bar
//!   (Bartmess 1994: 3.145 kJ/mol and 22.734 J/(mol·K) at 298.15 K, hence
//!   −3.63 kJ/mol; a test reproduces the two published figures).
//!
//! The reference electrode's absolute potential was derived under one of these
//! too. When both use the same one the choice cancels from `E°`; when they
//! differ the result is off by up to 38 mV per electron with nothing to show
//! for it. A reference whose convention is not the calculation's is refused.
//!
//! # Linear, so exact
//!
//! A potential is linear in the free energies; its interval is exact for the
//! stated error sources. One kilocalorie per mole is 43.4 mV for one electron.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::Combination;
use qemicore_common::units::{HARTREE_PER_EV, STANDARD_PRESSURE_PASCAL};
use qemicore_common::{QError, Result};
use qemicore_uq::propagate::{Propagated, Quantity, linear};

use super::quadrature::integrate;
use super::solution::Solvated;
use super::{StandardState, atomic_pressure, common_temperature, ideal_monatomic, invalid, kt};

/// How the electron's free energy is counted. See the module documentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElectronConvention {
    /// Zero free energy.
    Ion,
    /// Ideal gas at one bar, Boltzmann statistics.
    Boltzmann,
    /// Ideal gas at one bar, Fermi–Dirac statistics, relative to zero Kelvin.
    FermiDirac,
}

/// The thermodynamics of one electron under a convention, in atomic units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Electron {
    /// The convention.
    pub convention: ElectronConvention,
    /// Enthalpy, Hartree.
    pub enthalpy: f64,
    /// Entropy, Hartree per Kelvin.
    pub entropy: f64,
    /// Free energy, Hartree.
    pub free_energy: f64,
}

/// A reference electrode on the absolute scale.
#[derive(Debug, Clone, PartialEq)]
pub struct Reference {
    /// Its name and the source of its value, e.g. `SHE, 4.28 V (…)`.
    pub label: String,
    /// Its absolute potential in **volts**, with error sources in volts.
    pub absolute_potential: Quantity,
    /// The electron convention that value was derived under.
    pub convention: ElectronConvention,
}

/// A half-reaction, its reference and the rule for combining error sources.
#[derive(Debug, Clone, Copy)]
pub struct Input<'a> {
    /// The oxidized species.
    pub oxidized: &'a Solvated,
    /// The reduced species.
    pub reduced: &'a Solvated,
    /// Electrons transferred, `n ≥ 1`.
    pub electrons: u32,
    /// How the electron's free energy is counted.
    pub convention: ElectronConvention,
    /// The reference electrode.
    pub reference: &'a Reference,
    /// Rule combining distinct error sources.
    pub combination: Combination,
}

/// A reduction potential with its interval and the conventions it rests on.
#[derive(Debug, Clone, PartialEq)]
pub struct Potential {
    /// Temperature, Kelvin.
    pub temperature: f64,
    /// Electrons transferred.
    pub electrons: u32,
    /// `ΔG°` of `Ox + n e⁻ → Red` in solution, Hartree, including the
    /// electrons' term. The energy a potential target resolves to.
    pub free_energy: Propagated,
    /// The absolute potential, volts.
    pub absolute: Propagated,
    /// The potential against the reference electrode, volts.
    pub relative: Propagated,
    /// The electron's thermodynamics as counted.
    pub electron: Electron,
    /// The reference electrode's label, as supplied.
    pub reference: String,
    /// The standard state of both species: one mole per litre.
    pub standard_state: StandardState,
}

/// The reduction potential of `input`.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for zero electrons, records at different
/// temperatures, a malformed record or reference, a solvation convention that
/// does not fit its gas-phase record, or a reference electrode stated under a
/// different electron convention; and propagates cancellation and the errors
/// of [`electron`].
pub fn run(ctx: &Ctx, input: &Input<'_>) -> Result<Potential> {
    ctx.check_cancelled()?;
    if input.electrons == 0 {
        return Err(invalid(
            "redox.electrons",
            "a half-reaction transfers at least one electron".into(),
        ));
    }
    if input.reference.convention != input.convention {
        return Err(invalid(
            "redox.reference",
            format!(
                "the reference electrode {:?} is stated under the {:?} electron convention and \
                 the calculation uses {:?}; the two must agree, or the potential is shifted by \
                 the difference in the electron's free energy",
                input.reference.label, input.reference.convention, input.convention
            ),
        ));
    }
    input.reference.absolute_potential.validate()?;
    let temperature = common_temperature("redox", [&input.oxidized.gas, &input.reduced.gas])?;
    let electron = electron(ctx, input.convention, temperature)?;
    let n = f64::from(input.electrons);

    let combination = input.combination;
    let oxidized = input.oxidized.in_solution(ctx, 1.0, combination)?;
    let reduced = input.reduced.in_solution(ctx, 1.0, combination)?;
    let free_energy = linear::run(
        ctx,
        "ΔG°red(aq)",
        &[(1.0, &reduced.free_energy), (-1.0, &oxidized.free_energy)],
        -n * electron.free_energy,
        combination,
    )?;
    let cycle = free_energy.as_quantity()?;
    let volts_per_hartree = -(n * HARTREE_PER_EV).recip();
    let absolute = linear::run(
        ctx,
        "E°abs",
        &[(volts_per_hartree, &cycle)],
        0.0,
        combination,
    )?;
    let relative = linear::run(
        ctx,
        "E°",
        &[
            (volts_per_hartree, &cycle),
            (-1.0, &input.reference.absolute_potential),
        ],
        0.0,
        combination,
    )?;
    Ok(Potential {
        temperature,
        electrons: input.electrons,
        free_energy,
        absolute,
        relative,
        electron,
        reference: input.reference.label.clone(),
        standard_state: StandardState::MOLAR,
    })
}

/// The electron's enthalpy, entropy and free energy under `convention` at
/// `temperature` and one bar.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a non-positive or non-finite
/// temperature; [`QError::Unsupported`] when the Fermi–Dirac fugacity lies
/// outside the bracket searched, `|ln z| ≤` [`MAX_LOG_FUGACITY`];
/// [`QError::Numeric`] when a Fermi–Dirac integral does not converge; and
/// propagates cancellation.
pub fn electron(ctx: &Ctx, convention: ElectronConvention, temperature: f64) -> Result<Electron> {
    if !(temperature.is_finite() && temperature > 0.0) {
        return Err(invalid(
            "redox.temperature",
            format!("the temperature must be positive and finite, got {temperature} K"),
        ));
    }
    let (enthalpy, entropy, free_energy) = match convention {
        ElectronConvention::Ion => (0.0, 0.0, 0.0),
        ElectronConvention::Boltzmann => {
            let gas = ideal_monatomic("e-", 1.0, 2, temperature, STANDARD_PRESSURE_PASCAL)?;
            (gas.enthalpy(), gas.entropy, gas.gibbs())
        }
        ElectronConvention::FermiDirac => fermi_dirac(ctx, temperature)?,
    };
    Ok(Electron {
        convention,
        enthalpy,
        entropy,
        free_energy,
    })
}

/// Bracket of the Fermi–Dirac fugacity search, in `ln z`.
pub const MAX_LOG_FUGACITY: f64 = 60.0;

/// Bisections of that bracket: enough to resolve `ln z` to the last bit.
const FUGACITY_BISECTIONS: usize = 200;

/// The ideal spin-½ Fermi gas at one bar: `(H − H₀, S, G − H₀)` per electron.
///
/// With `λ` the thermal wavelength and `f_ν` the Fermi–Dirac integrals,
/// `p λ³/(2 k_BT) = f_{5/2}(z)` fixes the fugacity `z`; then
/// `H = (5/2) k_BT f_{5/2}/f_{3/2}` and `G = k_BT ln z` per particle. Both are
/// reported relative to the degenerate gas at zero Kelvin and the same
/// pressure, whose enthalpy and chemical potential per particle are its Fermi
/// energy `ε_F`, with `ε_F^{5/2} = (15π²/2) p (ħ²/2m)^{3/2}`.
fn fermi_dirac(ctx: &Ctx, temperature: f64) -> Result<(f64, f64, f64)> {
    let kt = kt(temperature);
    let pressure = atomic_pressure(STANDARD_PRESSURE_PASCAL);
    let wavelength_cubed = (std::f64::consts::TAU / kt).powf(1.5);
    let target = pressure * wavelength_cubed / (2.0 * kt);

    let five_halves = |log_z: f64| fermi_dirac_integral(ctx, 2.5, log_z);
    let (mut low, mut high) = (-MAX_LOG_FUGACITY, MAX_LOG_FUGACITY);
    if !(five_halves(low)? < target && target < five_halves(high)?) {
        return Err(QError::Unsupported {
            what: format!(
                "the Fermi-Dirac electron gas at {temperature} K and one bar: its fugacity is \
                 outside exp(±{MAX_LOG_FUGACITY})"
            ),
            hint: Some("use the Boltzmann or the ion convention at this temperature".into()),
        });
    }
    for _ in 0..FUGACITY_BISECTIONS {
        ctx.check_cancelled()?;
        let middle = 0.5 * (low + high);
        if middle <= low || middle >= high {
            break;
        }
        if five_halves(middle)? < target {
            low = middle;
        } else {
            high = middle;
        }
    }
    let log_z = 0.5 * (low + high);
    let ratio = five_halves(log_z)? / fermi_dirac_integral(ctx, 1.5, log_z)?;
    let fermi_energy =
        (7.5 * std::f64::consts::PI.powi(2) * pressure / 2.0_f64.powf(1.5)).powf(0.4);
    let enthalpy = 2.5 * kt * ratio;
    let free_energy = kt * log_z;
    Ok((
        enthalpy - fermi_energy,
        (enthalpy - free_energy) / temperature,
        free_energy - fermi_energy,
    ))
}

/// `f_ν(z) = Γ(ν)⁻¹ ∫₀^∞ x^{ν−1}/(e^{x}/z + 1) dx` for `ν = 3/2` or `5/2`.
///
/// In `x = t²` the integrand `2 t^{2ν−1}/(e^{t² − ln z} + 1)` is smooth at the
/// origin. The upper limit is where the occupation has fallen below `e⁻⁶⁰`.
fn fermi_dirac_integral(ctx: &Ctx, order: f64, log_z: f64) -> Result<f64> {
    let root_pi = std::f64::consts::PI.sqrt();
    // Γ(3/2) = √π/2 and Γ(5/2) = 3√π/4.
    let gamma = if (order - 1.5).abs() < f64::EPSILON {
        0.5 * root_pi
    } else {
        0.75 * root_pi
    };
    let power = 2.0 * order - 1.0;
    let integrand = |t: f64| 2.0 * t.powf(power) / ((t * t - log_z).exp() + 1.0);
    let edge = log_z.max(0.0);
    let mut breakpoints = vec![0.0];
    if edge > 0.0 {
        breakpoints.push(edge.sqrt());
    }
    breakpoints.push((edge + 60.0).sqrt());
    let integral = integrate(ctx, "answers.redox.fermi_dirac", &integrand, &breakpoints)?;
    Ok(integral.value / gamma)
}

#[cfg(test)]
mod tests {
    use super::*;

    const KJ_PER_MOL: f64 = 2_625.499_639_479_3;
    /// `k_B N_A` in J/(mol·K), exact, over the Hartree in kJ/mol.
    const R_KJ: f64 = 1.380_649e-23 * 6.022_140_76e23 / 1000.0;

    /// Bartmess, J. Phys. Chem. 98, 6420 (1994): the electron at
    /// 298.15 K and 0.1 MPa. Boltzmann statistics: `H = 5/2 RT` = 6.197
    /// kJ/mol, `S` = 20.979 J/(mol·K). Fermi–Dirac: 3.145 kJ/mol,
    /// 22.734 J/(mol·K), hence `G = H − TS` = −3.633 kJ/mol.
    #[test]
    fn the_electron_matches_bartmess_under_both_statistics() {
        let ctx = Ctx::new();
        let in_kj = |e: Electron| {
            (
                e.enthalpy * KJ_PER_MOL,
                e.entropy * KJ_PER_MOL * 1000.0,
                e.free_energy * KJ_PER_MOL,
            )
        };
        let (h, s, g) = in_kj(electron(&ctx, ElectronConvention::Boltzmann, 298.15).unwrap());
        assert!((h - 2.5 * R_KJ * 298.15).abs() < 1e-6);
        assert!((h - 6.197).abs() < 1e-3 && (s - 20.979).abs() < 2e-3);
        assert!((g - (h - 298.15 * s / 1000.0)).abs() < 1e-9);

        let (h, s, g) = in_kj(electron(&ctx, ElectronConvention::FermiDirac, 298.15).unwrap());
        assert!((h - 3.145).abs() < 1e-3, "H = {h}");
        assert!((s - 22.734).abs() < 2e-3, "S = {s}");
        assert!((g - (h - 298.15 * s / 1000.0)).abs() < 1e-9);
        assert!((g - -3.633).abs() < 2e-3, "G = {g}");

        let ion = electron(&ctx, ElectronConvention::Ion, 298.15).unwrap();
        assert_eq!(
            (ion.enthalpy, ion.entropy, ion.free_energy),
            (0.0, 0.0, 0.0)
        );
    }

    /// Far above the degeneracy temperature the two statistics must agree:
    /// the Fermi–Dirac integrals reduce to the fugacity itself.
    #[test]
    fn fermi_dirac_reduces_to_boltzmann_when_the_gas_is_dilute() {
        let ctx = Ctx::new();
        // The leading correction is −z/2^ν relative: 7e-10 and 1.6e-5 at most.
        for (log_z, tolerance) in [(-20.0, 1e-9), (-10.0, 2e-5)] {
            let z = f64::exp(log_z);
            for order in [1.5, 2.5] {
                let f = fermi_dirac_integral(&ctx, order, log_z).unwrap();
                assert!((f / z - 1.0).abs() < tolerance, "f_{order}({z}) = {f}");
            }
        }
        // And the leading quantum correction is −z²/2^ν.
        let (log_z, z) = (-3.0, f64::exp(-3.0));
        let series = |nu: f64| {
            z - z * z / 2.0_f64.powf(nu) + z.powi(3) / 3.0_f64.powf(nu)
                - z.powi(4) / 4.0_f64.powf(nu)
        };
        for order in [1.5, 2.5] {
            let f = fermi_dirac_integral(&ctx, order, log_z).unwrap();
            assert!((f - series(order)).abs() < 1e-7);
        }
        // At 20 000 K the electron gas at one bar is dilute: per particle the
        // enthalpies agree, each measured from its own zero.
        let hot = 20_000.0;
        let boltzmann = electron(&ctx, ElectronConvention::Boltzmann, hot).unwrap();
        let (h, s, g) = fermi_dirac(&ctx, hot).unwrap();
        let fermi_energy = boltzmann.enthalpy - h;
        assert!(fermi_energy > 0.0 && fermi_energy < 0.02 * boltzmann.enthalpy);
        assert!((s / boltzmann.entropy - 1.0).abs() < 1e-4);
        assert!((g + fermi_energy - boltzmann.free_energy).abs() < 1e-4 * boltzmann.enthalpy);
    }

    #[test]
    fn a_temperature_no_gas_exists_at_is_refused() {
        let ctx = Ctx::new();
        for convention in [
            ElectronConvention::Ion,
            ElectronConvention::Boltzmann,
            ElectronConvention::FermiDirac,
        ] {
            assert!(electron(&ctx, convention, 0.0).is_err());
            assert!(electron(&ctx, convention, f64::NAN).is_err());
        }
        // Deep in the degenerate regime the fugacity leaves the bracket.
        assert!(matches!(
            electron(&ctx, ElectronConvention::FermiDirac, 1.0),
            Err(QError::Unsupported { .. })
        ));
    }
}
