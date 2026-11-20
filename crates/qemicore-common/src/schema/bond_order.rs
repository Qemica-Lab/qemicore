//! Explicit conventions and provenance for population-based bond indices.
use crate::QError;
use serde::{Deserialize, Serialize};

/// An unavailable diagnostic is not a zero bond index.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum BondOrderResult {
    /// Every unordered atom pair, including numerical zeros and negative Mayer indices.
    Computed {
        /// Indices and their basis/density convention.
        #[serde(flatten)]
        data: BondOrderBlock,
    },
    /// The requested diagnostic could not be evaluated; the energy may survive.
    Unavailable {
        /// Typed reason for the missing indices.
        error: QError,
    },
}

/// Mayer and total-density Löwdin-Wiberg indices of one reference density.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BondOrderBlock {
    /// Versioned mathematical and packing convention.
    pub method: String,
    /// Reference-density interpretation, not inferred from the energy method.
    pub density: String,
    /// Dimensionless population indices; not an energy or a distance.
    pub unit: String,
    /// Number of atom labels in the input order.
    pub atoms: usize,
    /// Number of ordered AO functions.
    pub functions: usize,
    /// Unnormalized electron count Tr(P S).
    pub electrons: f64,
    /// Unnormalized spin count Tr((P_alpha-P_beta) S), if supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin_electrons: Option<f64>,
    /// Numerical relative max-element root residual, not a bond-index error bound.
    pub overlap_root_residual: f64,
    /// Upper-triangle lexicographic packing; atom diagonals are excluded.
    pub pairs: Vec<BondOrderPair>,
    /// Basis/spin conventions, physical limitations and numerical scope.
    pub model: String,
}

/// One unordered pair, indexed in the original molecule's atom order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BondOrderPair {
    /// Zero-based atom indices, first strictly less than second.
    pub atoms: [usize; 2],
    /// Mayer index, including the spin-density term.
    pub mayer: f64,
    /// Contribution of spin density to the Mayer index.
    pub mayer_spin: f64,
    /// Squared spin-summed density in the symmetric Löwdin basis.
    pub wiberg_lowdin: f64,
}
