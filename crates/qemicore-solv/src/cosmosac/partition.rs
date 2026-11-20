//! Partition coefficients, transfer free energies and the vapour-pressure
//! route to a solvation free energy.
//!
//! COSMO-SAC predicts activity coefficients and nothing else. Every
//! quantity here is an activity coefficient combined with data the model
//! does not predict, and the function names say which:
//!
//! - **A partition coefficient** between two liquid phases needs only `γ∞`
//!   in each and the phases' molar volumes (concentration, not mole
//!   fraction, units): `K_{A/B} = c_A/c_B = γ∞_B V_B / (γ∞_A V_A)`. The
//!   molar volumes are inputs: the cavity volume of [`super::Component`] is
//!   not a liquid's molar volume. [`octanol_water`] supplies water-saturated
//!   1-octanol and pure water at 25 °C.
//! - **A transfer free energy** is `−RT ln K`, with the same inputs.
//! - **A solvation free energy** from the gas needs the pure solute's
//!   vapour pressure, which COSMO-SAC 2002/2010 cannot predict (the
//!   vapour-pressure extensions of Lin *et al.* add fitted cavity and
//!   dispersion terms not implemented here). With an experimental `p_vap`,
//!   Henry's law gives the Ben-Naim (1 M gas to 1 M solution) value
//!   `ΔG* = RT ln(γ∞ p_vap V_S / RT)`: [`solvation_free_energy`].

use qemicore_common::units::HARTREE_PER_KCAL_MOL;
use qemicore_common::{QError, Result};

use super::activity::activity;
use super::parameters::Parameters;
use super::profile::Component;

/// Molar gas constant, J mol⁻¹ K⁻¹ (CODATA 2018, exact).
pub const GAS_CONSTANT_SI: f64 = 8.314_462_618;

/// Molar volume of pure water at 25 °C, cm³/mol: 18.015 28 g/mol over
/// 0.997 047 g/cm³.
pub const WATER_MOLAR_VOLUME: f64 = 18.015_28 / 0.997_047;

/// Mole fraction of water in water-saturated 1-octanol at 25 °C, from
/// Lang's (2012) mass fraction 48.91 mg/g (water 18.015 28, octanol
/// 130.2279 g/mol).
pub const WET_OCTANOL_WATER_FRACTION: f64 =
    (48.91 / 18.015_28) / (48.91 / 18.015_28 + 951.09 / 130.2279);

/// Molar volume of water-saturated 1-octanol at 25 °C, cm³/mol: Lang's
/// density 831.7 kg/m³ and the mass fraction above.
pub const WET_OCTANOL_MOLAR_VOLUME: f64 = 1.0e6 / 831.7 / (48.91 / 18.015_28 + 951.09 / 130.2279);

/// A liquid phase: its components, their mole fractions and its molar
/// volume.
#[derive(Debug, Clone, Copy)]
pub struct Phase<'a> {
    /// The liquid's components.
    pub components: &'a [Component],
    /// Their mole fractions, summing to one.
    pub x: &'a [f64],
    /// The liquid's molar volume, cm³/mol.
    pub molar_volume: f64,
}

/// A partition of one solute between two phases.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Partition {
    /// `ln γ∞` of the solute in phase A.
    pub ln_gamma_a: f64,
    /// `ln γ∞` of the solute in phase B.
    pub ln_gamma_b: f64,
    /// `log₁₀ (c_A/c_B)`.
    pub log10_k: f64,
    /// The transfer free energy from B to A, `−RT ln K`, Hartree.
    pub transfer_free_energy: f64,
}

/// `ln γ∞` of `solute` in `phase` at `t` K.
///
/// # Errors
/// As [`activity`].
pub fn ln_gamma_infinite(
    parameters: &Parameters,
    solute: &Component,
    phase: &Phase<'_>,
    t: f64,
) -> Result<f64> {
    let mut components = phase.components.to_vec();
    components.push(solute.clone());
    let mut x = phase.x.to_vec();
    x.push(0.0);
    let act = activity(parameters, &components, &x, t)?;
    Ok(act.ln_gamma[components.len() - 1])
}

/// The partition of `solute` between phases `a` and `b` at `t` K (module
/// documentation).
///
/// # Errors
/// As [`activity`], and [`QError::InvalidInput`] for a non-positive molar
/// volume.
pub fn partition(
    parameters: &Parameters,
    solute: &Component,
    a: &Phase<'_>,
    b: &Phase<'_>,
    t: f64,
) -> Result<Partition> {
    for phase in [a, b] {
        if !(phase.molar_volume.is_finite() && phase.molar_volume > 0.0) {
            return Err(QError::InvalidInput {
                field: "cosmosac.phase.molar_volume".into(),
                message: format!("must be positive, got {} cm³/mol", phase.molar_volume),
            });
        }
    }
    let ln_gamma_a = ln_gamma_infinite(parameters, solute, a, t)?;
    let ln_gamma_b = ln_gamma_infinite(parameters, solute, b, t)?;
    let ln_k = ln_gamma_b - ln_gamma_a + (b.molar_volume / a.molar_volume).ln();
    let rt_kcal = GAS_CONSTANT_SI * t / 4184.0;
    Ok(Partition {
        ln_gamma_a,
        ln_gamma_b,
        log10_k: ln_k / std::f64::consts::LN_10,
        transfer_free_energy: -rt_kcal * ln_k * HARTREE_PER_KCAL_MOL,
    })
}

/// The 1-octanol/water partition of `solute`: phase A water-saturated
/// 1-octanol (`octanol` and `water` at [`WET_OCTANOL_WATER_FRACTION`]),
/// phase B pure water, molar volumes [`WET_OCTANOL_MOLAR_VOLUME`] and
/// [`WATER_MOLAR_VOLUME`]; `log10_k` is then `log P_ow`. The mutual
/// solubility is Lang's measured 25 °C value, not COSMO-SAC's prediction, and
/// is used at any `t`.
///
/// # Errors
/// As [`partition`].
pub fn octanol_water(
    parameters: &Parameters,
    solute: &Component,
    octanol: &Component,
    water: &Component,
    t: f64,
) -> Result<Partition> {
    let wet = [octanol.clone(), water.clone()];
    let x_wet = [1.0 - WET_OCTANOL_WATER_FRACTION, WET_OCTANOL_WATER_FRACTION];
    let pure = [water.clone()];
    partition(
        parameters,
        solute,
        &Phase {
            components: &wet,
            x: &x_wet,
            molar_volume: WET_OCTANOL_MOLAR_VOLUME,
        },
        &Phase {
            components: &pure,
            x: &[1.0],
            molar_volume: WATER_MOLAR_VOLUME,
        },
        t,
    )
}

/// The Ben-Naim solvation free energy (1 M ideal gas to 1 M ideal-dilute
/// solution) of a solute with `ln γ∞` in a solvent of molar volume
/// `molar_volume` (cm³/mol), given the pure solute's **experimental** vapour
/// pressure `vapour_pressure` (Pa) at `t` K, Hartree:
/// `ΔG* = RT ln(γ∞ p_vap V_S / RT)`.
///
/// # Errors
/// [`QError::InvalidInput`] for a non-finite `ln γ∞` or a non-positive
/// pressure, volume or temperature.
pub fn solvation_free_energy(
    ln_gamma_infinite: f64,
    vapour_pressure: f64,
    molar_volume: f64,
    t: f64,
) -> Result<f64> {
    if !ln_gamma_infinite.is_finite()
        || [vapour_pressure, molar_volume, t]
            .iter()
            .any(|v| !(v.is_finite() && *v > 0.0))
    {
        return Err(QError::InvalidInput {
            field: "cosmosac.solvation_free_energy".into(),
            message: format!(
                "need finite ln γ∞ and positive p_vap, V_S and T; got {ln_gamma_infinite}, \
                 {vapour_pressure} Pa, {molar_volume} cm³/mol, {t} K"
            ),
        });
    }
    let rt = GAS_CONSTANT_SI * t;
    let volume_m3 = molar_volume * 1e-6;
    let ln_ratio = ln_gamma_infinite + (vapour_pressure * volume_m3 / rt).ln();
    Ok(rt / 4184.0 * ln_ratio * HARTREE_PER_KCAL_MOL)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lang_octanol_constants_reproduce_his_numbers() {
        assert!((WET_OCTANOL_WATER_FRACTION - 0.271).abs() < 1e-3);
        assert!((WET_OCTANOL_MOLAR_VOLUME - 120.0).abs() < 0.1);
        assert!((WATER_MOLAR_VOLUME - 18.069).abs() < 1e-3);
    }

    #[test]
    fn the_vapour_pressure_route_gives_methanol_hydration_from_its_gamma() {
        // Methanol: γ∞ in water about 1.6 and p_vap 16.9 kPa at 25 °C give
        // about −5.1 kcal/mol, the measured hydration free energy.
        let dg = solvation_free_energy(1.6_f64.ln(), 16_900.0, WATER_MOLAR_VOLUME, 298.15).unwrap()
            / HARTREE_PER_KCAL_MOL;
        assert!((dg + 5.1).abs() < 0.2, "{dg}");
        assert!(solvation_free_energy(0.0, -1.0, 18.0, 298.15).is_err());
    }
}
