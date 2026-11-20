//! Explicit Raman conditions and additive, ordered absolute cross sections.
use serde::{Deserialize, Serialize};

/// Opt-in off-resonant harmonic cross sections. Neither condition has a default.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RamanIntensitySpec {
    /// Vacuum incident wavelength in nm, finite and positive.
    pub laser_wavelength_nm: f64,
    /// Vibrational population temperature in kelvin, finite and nonnegative.
    /// Independent of thermochemistry's conditions and frequency scales.
    pub temperature_kelvin: f64,
}

/// Absolute differential cross sections from the reported static activities.
/// Result fields, unlike request fields, are extensible on deserialization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RamanIntensityBlock {
    /// Versioned native normalization and thermal convention.
    pub method: String,
    /// Molecular orientation, observation and polarization convention.
    pub geometry: String,
    /// Explicit input vacuum laser wavelength, nm.
    pub laser_wavelength_nm: f64,
    /// Explicit input population temperature, kelvin.
    pub temperature_kelvin: f64,
    /// Incident photon energy actually used, Hartree.
    pub incident_energy_hartree: f64,
    /// Thermal energy kT actually used, Hartree.
    pub thermal_energy_hartree: f64,
    /// Normal-mode order, null for nonpositive frequencies; dark modes remain.
    pub lines: Vec<Option<RamanIntensityLine>>,
}

/// A positive-frequency vibrational band, including a zero-activity band.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RamanIntensityLine {
    /// Absent if the mode energy equals or exceeds the incident photon energy.
    pub stokes: Option<RamanIntensityChannel>,
    /// Open channel with zero strength at exactly zero population temperature.
    pub anti_stokes: RamanIntensityChannel,
}

/// An energetically open scattered-light channel; these are not measured counts.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RamanIntensityChannel {
    /// Positive scattered photon energy, Hartree.
    pub scattered_energy_hartree: f64,
    /// Scattered power per incident irradiance and solid angle, m^2/sr.
    pub power_m2_sr: f64,
    /// Scattered photon rate per incident photon flux and solid angle, m^2/sr.
    pub photon_m2_sr: f64,
}
