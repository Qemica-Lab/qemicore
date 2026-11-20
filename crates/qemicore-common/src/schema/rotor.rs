//! Explicit supplied-potential rotor requests and thermochemistry provenance.
use serde::{Deserialize, Serialize};

pub mod scan;

/// Absolute refinement tolerances, with no empirical defaults.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RotorTolerances {
    /// Ground/mean/Helmholtz energy change limit, Hartree.
    pub energy_hartree: f64,
    /// Entropy change limit, Hartree/K.
    pub entropy_hartree_per_kelvin: f64,
    /// Heat-capacity change limit, Hartree/K.
    pub heat_capacity_hartree_per_kelvin: f64,
    /// Dimensionless log-partition change limit.
    pub log_partition: f64,
    /// Modeled omitted/retained partition ratio limit in (0,1].
    pub tail_ratio: f64,
}

/// One original harmonic mode explicitly replaced by a supplied quantum rotor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RotorSpec {
    /// Unique zero-based position in the original frequency array.
    pub mode: usize,
    /// Positive constant reduced inertia in electron-mass Bohr squared.
    pub inertia_au: f64,
    /// Potential constant relative to the same molecular electronic reference.
    pub offset_hartree: f64,
    /// Ordered cosine/sine pairs from harmonic one, at most 64 pairs.
    pub coefficients_hartree: Vec<[f64; 2]>,
    /// Explicit conventional symmetry divisor, compatible with every harmonic.
    pub symmetry: u32,
    /// Three to sixteen increasing cutoffs in 1..=128.
    pub cutoffs: Vec<u32>,
    /// Explicit all-observable convergence controls at the job temperature.
    pub tolerances: RotorTolerances,
}

/// Finite-state rotor statistics at the molecular thermochemistry temperature.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorThermal {
    /// Natural log partition, including supplied offset and symmetry division.
    pub log_partition: f64,
    /// Ground energy including supplied offset; not automatically harmonic ZPE.
    pub ground_energy_hartree: f64,
    /// Mean energy including supplied offset, Hartree.
    pub energy_hartree: f64,
    /// Entropy, Hartree/K.
    pub entropy_hartree_per_kelvin: f64,
    /// Constant-volume heat capacity, Hartree/K.
    pub heat_capacity_hartree_per_kelvin: f64,
    /// Helmholtz energy, Hartree.
    pub helmholtz_hartree: f64,
}

/// Offset-independent changes from the preceding scheduled cutoff.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorChanges {
    /// Ground energy change, Hartree.
    pub ground_energy_hartree: f64,
    /// Mean energy change, Hartree.
    pub energy_hartree: f64,
    /// Helmholtz energy change, Hartree.
    pub helmholtz_hartree: f64,
    /// Entropy change, Hartree/K.
    pub entropy_hartree_per_kelvin: f64,
    /// Heat-capacity change, Hartree/K.
    pub heat_capacity_hartree_per_kelvin: f64,
    /// Dimensionless log-partition change.
    pub log_partition: f64,
}

/// One executed refinement step; the first is only a comparison baseline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorStep {
    /// Executed Fourier cutoff.
    pub cutoff: u32,
    /// Ground energy excluding the supplied offset, Hartree.
    pub relative_ground_energy_hartree: f64,
    /// Algebraic finite-matrix eigenpair residual, Hartree.
    pub eigenpair_residual_hartree: f64,
    /// Absent at the first cutoff; otherwise adjacent-cutoff changes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub changes: Option<RotorChanges>,
    /// Log modeled omitted/retained partition bound, not a total-error bound.
    pub log_tail_ratio_bound: f64,
    /// Consecutive passing intervals; a successful final step has two.
    pub stable_intervals: u8,
}

/// A supplied model, its spectrum and convergence history in original mode order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorRecord {
    /// Canonical input model, including original mode index and tolerances.
    pub model: RotorSpec,
    /// Original, unscaled positive frequency that was excluded, cm^-1.
    pub raw_wavenumber_cm1: f64,
    /// Explicit observed-convergence status; not physical validation.
    pub status: String,
    /// Final Fourier cutoff.
    pub cutoff: u32,
    /// Ascending levels excluding the supplied constant potential offset.
    pub levels_relative_to_offset_hartree: Vec<f64>,
    /// Final finite-state statistics at the enclosing thermochemistry temperature.
    pub thermal: RotorThermal,
    /// Every executed refinement step.
    pub history: Vec<RotorStep>,
}

/// Distinct torsional terms alongside corrected molecular U/H/G/S totals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorBlock {
    /// Versioned native job-composition convention.
    pub method: String,
    /// Explicit methodological limits and supplied-reference convention.
    pub model_note: String,
    /// Remaining harmonic ZPE plus supplied-offset torsional ground energies.
    pub ground_energy_correction_hartree: f64,
    /// Sum of rotor entropies, additional to the four harmonic-block components.
    pub entropy_torsional_hartree_per_kelvin: f64,
    /// One record per selected mode in ascending original mode order.
    pub records: Vec<RotorRecord>,
}
