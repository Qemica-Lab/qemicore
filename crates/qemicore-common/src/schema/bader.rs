//! Native molecular attraction-basin controls and additive result records.
use crate::{QError, units::Length};
use serde::{Deserialize, Serialize};

/// Independent molecular grid and geometric association policy. These are
/// numerical controls, not a population-accuracy target.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(default, deny_unknown_fields)]
pub struct BaderSpec {
    /// Isotropic point spacing, serialized in Bohr.
    pub spacing: Length,
    /// Margin outside the nuclear bounding box, serialized in Bohr.
    pub padding: Length,
    /// Every maximum-plateau sample must fall inside exactly one nucleus's
    /// ball of this radius. No nearest-nucleus fallback is used.
    pub association_radius: Length,
}
impl Default for BaderSpec {
    fn default() -> Self {
        Self {
            spacing: Length::bohr(0.2),
            padding: Length::bohr(5.0),
            association_radius: Length::bohr(0.5),
        }
    }
}

/// Requested analysis, retaining diagnostic failures separately from energy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum BaderResult {
    /// Grid integration succeeded; geometric atom assignment may be incomplete.
    Computed {
        /// Basin and atom diagnostics.
        #[serde(flatten)]
        data: Box<BaderBlock>,
    },
    /// No usable grid integration was produced.
    Unavailable {
        /// Typed refusal.
        error: QError,
    },
}

/// Unrenormalized finite-box populations of the SCF reference density.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BaderBlock {
    /// Versioned flux, plateau, box and association convention.
    pub method: String,
    /// Density-source convention. Ordinary jobs use `scf-spin-summed`, including
    /// correlated-energy jobs; native X2C populations explicitly label their
    /// scalar picture-changed total density.
    pub density: String,
    /// Full hash of the actual geometry, charge and multiplicity analyzed.
    pub geometry_hash: String,
    /// First sample in Bohr; cells extend half a spacing beyond outer samples.
    pub origin_bohr: [f64; 3],
    /// Actual isotropic step, in Bohr.
    pub spacing_bohr: f64,
    /// Requested nuclear-box padding, in Bohr.
    pub padding_bohr: f64,
    /// Geometric association radius, in Bohr; not a physical basin radius.
    pub association_radius_bohr: f64,
    /// Grid shape; third axis fastest.
    pub counts: [usize; 3],
    /// Total grid samples.
    pub points: usize,
    /// Samples in non-singleton exact plateaus, including nonmaximal ones.
    pub plateau_points: usize,
    /// All discrete sinks, including unassigned and boundary maxima.
    pub basins: Vec<BaderBasin>,
    /// Nuclear charge minus the uniquely associated basin population. Null
    /// means unresolved, never zero electrons or a guessed atomic charge.
    pub charges: Vec<Option<f64>>,
    /// Atom-ordered alpha-minus-beta populations, with the same null policy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin: Option<Vec<Option<f64>>>,
    /// Raw grid integral of total density.
    pub electrons: f64,
    /// Expected molecular electron count, not imposed on the integration.
    pub expected_electrons: f64,
    /// Integrated minus expected electron count; not a per-atom error bound.
    pub electron_difference: f64,
    /// Sum of basin populations minus the raw grid integral (roundoff check).
    pub partition_difference: f64,
    /// Electrons in basins with no accepted atomic association.
    pub unassigned_electrons: f64,
    /// Density integral over the outermost layer of cells, counted once.
    /// Diagnostic only: this is not an estimate of missing exterior density.
    pub boundary_electrons: f64,
    /// Maximum density on the outermost sample layer, electrons/Bohr cubed.
    pub boundary_max_density: f64,
    /// Raw spin-density integral, if spin matrices were supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub integrated_spin: Option<f64>,
    /// Expected alpha-minus-beta electron count, if requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_spin: Option<f64>,
    /// Optional independent box/spacing convergence history. Absent for legacy
    /// fixed-grid jobs; numerical stability is not a chemical-error certificate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convergence: Option<super::bader_convergence::BaderConvergenceInfo>,
}

/// One sink and its raw integrated fields; no atom association is implicit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BaderBasin {
    /// Smallest flat index in the maximum plateau.
    pub representative: usize,
    /// Position of that sample, in Bohr.
    pub position_bohr: [f64; 3],
    /// Number of samples in the maximum plateau.
    pub maximum_points: usize,
    /// Density at the maximum, electrons/Bohr cubed.
    pub maximum_density: f64,
    /// Maximum plateau touches the finite box boundary.
    pub boundary_maximum: bool,
    /// Zero-based input atom index, or null for unresolved association.
    pub atom: Option<usize>,
    /// `unique_radius`, `boundary_maximum`, `outside_radius`,
    /// `ambiguous_plateau`, or `multiple_maxima`; diagnostic, not chemistry.
    pub assignment: String,
    /// Integrated electrons, without renormalization.
    pub population: f64,
    /// Integrated basin volume, Bohr cubed.
    pub volume_bohr3: f64,
    /// Integrated alpha-minus-beta density, when supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin: Option<f64>,
}
