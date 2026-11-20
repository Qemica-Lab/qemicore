//! Iterative stockholder request controls and forward-compatible results.
use crate::QError;
use serde::{Deserialize, Serialize};

/// Optional controls; the workflow records all resolved defaults in identity.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HirshfeldISpec {
    /// Maximum population updates; default 200.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<u32>,
    /// Population residual/unassigned-mass threshold in electrons; default 1e-6.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convergence: Option<f64>,
    /// Reference-population mixing fraction in (0,1]; default one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixing: Option<f64>,
}

/// Property outcome, separate from the converged molecular energy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum HirshfeldIResult {
    /// A partition was evaluated; inspect its explicit convergence flag.
    Computed {
        /// Iteration and reference diagnostics.
        #[serde(flatten)]
        data: Box<HirshfeldIBlock>,
    },
    /// No usable partition; atomic SCF and provider failures remain typed.
    Unavailable {
        /// Refusal details.
        error: QError,
    },
}

/// Raw populations of the molecular SCF density, without charge renormalization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct HirshfeldIBlock {
    /// Versioned reference and iteration convention.
    pub method: String,
    /// Always scf-spin-summed, also on correlated-energy jobs.
    pub density: String,
    /// Exact analyzed molecular geometry, charge and multiplicity identity.
    pub geometry_hash: String,
    /// Atomic-reference basis, matching the molecular basis name.
    pub basis: String,
    /// Nuclear charges minus populations, in atom order.
    pub charges: Vec<f64>,
    /// Final raw assigned populations.
    pub populations: Vec<f64>,
    /// Populations defining the last interpolated atomic references.
    pub reference_populations: Vec<f64>,
    /// Fixed-point residual and unassigned mass meet the requested threshold.
    pub converged: bool,
    /// Partition evaluations performed.
    pub iterations: u32,
    /// Unmixed maximum absolute population residual.
    pub residual: f64,
    /// Resolved iteration ceiling.
    pub max_iterations: u32,
    /// Resolved numerical stopping threshold, not physical charge uncertainty.
    pub convergence: f64,
    /// Resolved reference-population mixing.
    pub mixing: f64,
    /// Integrated molecular electron density.
    pub electrons: f64,
    /// Electron count of the molecular request.
    pub expected_electrons: f64,
    /// Integrated final reference promolecule density.
    pub promolecule_electrons: f64,
    /// Molecular mass at samples where every reference is exactly zero.
    pub unassigned_electrons: f64,
    /// Independent molecular quadrature settings.
    pub grid: super::job::GridSpec,
    /// Actual quadrature samples.
    pub points: usize,
    /// Distinct integer-ion calculations, in element/population order.
    pub references: Vec<IonicReference>,
}

/// Native finite-basis ion, not a physical binding or ground-state certificate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct IonicReference {
    /// Nuclear charge.
    pub z: u32,
    /// Integer electron population.
    pub electrons: u32,
    /// Explicit Aufbau/Hund multiplicity used by the native reference SCF.
    pub multiplicity: u32,
    /// Reference total energy in Hartree; zero for the bare nucleus.
    pub energy_hartree: f64,
    /// Native SCF cycles; zero for the analytic empty reference.
    pub iterations: u32,
    /// Native SCF residual; absent for the analytic empty reference.
    pub residual: Option<f64>,
    /// Trace of the reference density with its overlap.
    pub density_electrons: f64,
}
