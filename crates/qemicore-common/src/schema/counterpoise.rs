//! Explicit fixed-geometry fragment counterpoise requests and results.
use crate::QError;
use serde::{Deserialize, Serialize};

/// A complete disjoint partition of the input atoms; no connectivity inference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CounterpoiseSpec {
    /// Two or more fragments in the reported and identity-bearing order.
    pub fragments: Vec<FragmentSpec>,
}

/// A fragment at its geometry in the complex, with explicit electron/spin state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FragmentSpec {
    /// Zero-based input atom indices, canonicalized in ascending order.
    pub atoms: Vec<usize>,
    /// Integer fragment charge; fragment charges must sum to the complex charge.
    pub charge: i32,
    /// Spin multiplicity; must define a nonempty valid electron occupation.
    pub multiplicity: u32,
}

/// Counterpoise is a separate interaction-energy result, not an absolute error bar.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum CounterpoiseResult {
    /// Every own-basis and ghost-basis calculation converged.
    Computed {
        /// Fixed-geometry energies and solver diagnostics.
        #[serde(flatten)]
        data: Box<CounterpoiseBlock>,
    },
    /// A fragment calculation failed; no partial correction is supplied.
    Unavailable {
        /// Typed failure, distinct from the retained complex calculation.
        error: QError,
    },
}

/// Unrenormalized Boys–Bernardi energy differences in Hartree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CounterpoiseBlock {
    /// Versioned fragment/reference convention.
    pub method: String,
    /// Complex geometry, charge and multiplicity identity.
    pub geometry_hash: String,
    /// Embedded orbital basis shared by the complex and ghost calculations.
    pub basis: String,
    /// Uncorrected complex total energy; the ordinary energy block is unchanged.
    pub complex_energy: f64,
    /// Complex energy minus the sum of own-basis fragment energies.
    pub uncorrected_interaction: f64,
    /// Complex energy minus the sum of full-basis fragment energies.
    pub corrected_interaction: f64,
    /// Sum of own-basis minus full-basis fragment energies; not a CBS error bound.
    pub correction: f64,
    /// Complex total energy plus the correction, at the same frozen geometry.
    pub corrected_total: f64,
    /// Exactly two calculations per fragment, in request order.
    pub fragments: Vec<FragmentResult>,
}

/// Both basis choices for one explicit fragment, without geometric relaxation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FragmentResult {
    /// Canonical input partition and electron state.
    pub fragment: FragmentIdentity,
    /// Only the fragment's own basis functions.
    pub own: FragmentEnergy,
    /// All complex basis functions, but only this fragment's nuclear charges.
    pub ghost: FragmentEnergy,
}

/// Forward-compatible output identity, separate from the strict input schema.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FragmentIdentity {
    /// Canonical zero-based atom indices.
    pub atoms: Vec<usize>,
    /// Integer charge.
    pub charge: i32,
    /// Spin multiplicity.
    pub multiplicity: u32,
}

impl From<FragmentSpec> for FragmentIdentity {
    fn from(value: FragmentSpec) -> Self {
        Self {
            atoms: value.atoms,
            charge: value.charge,
            multiplicity: value.multiplicity,
        }
    }
}

/// Native reference diagnostics for an individual fragment calculation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FragmentEnergy {
    /// Actual RHF/UHF/ROHF reference; open HF/MP2 fragments use UHF.
    pub reference: String,
    /// Number of orbital functions, including any ghost functions.
    pub basis_functions: usize,
    /// Total electronic plus nuclear energy, including correlation if requested.
    pub total: f64,
    /// Mean-field total energy in Hartree.
    pub scf: f64,
    /// All-electron MP2 contribution; absent on HF/KS jobs.
    pub correlation: Option<f64>,
    /// Native SCF cycles.
    pub iterations: u32,
    /// Native final commutator residual.
    pub residual: f64,
    /// UHF spin expectation, when an unrestricted reference was used.
    pub s_squared: Option<f64>,
    /// Molecular quadrature electron count on KS fragments.
    pub grid_electrons: Option<f64>,
    /// Smallest MP2 denominator; absent without correlation or excitation pairs.
    pub smallest_denominator: Option<f64>,
}
