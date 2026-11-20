//! Explicit native matching controls and retained local correspondence evidence.
use serde::{Deserialize, Serialize};

/// Explicit policy for the primary-geometry candidate tangent.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "kebab-case")]
pub enum RotorTangentSource {
    /// Legacy rigid-fragment matching; refused for relaxed models.
    #[default]
    RigidFragment,
    /// Each declared model supplies its own rigid or relaxed local path.
    ModelPath,
}

impl RotorTangentSource {
    // Serde's skip predicate receives a reference to the field.
    #[allow(clippy::trivially_copy_pass_by_ref)]
    fn is_rigid(&self) -> bool {
        *self == Self::RigidFragment
    }
}

/// Explicit, uncalibrated gates for automatic mode adoption on supplied axes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RotorMatchingSpec {
    /// Omitted legacy policy preserves existing canonical identities.
    #[serde(default, skip_serializing_if = "RotorTangentSource::is_rigid")]
    pub tangent_source: RotorTangentSource,
    /// Nonnegative adjacent-frequency tolerance; grouping is transitive.
    pub degeneracy_tolerance_cm1: f64,
    /// Minimum winning group support, in (0, 1].
    pub minimum_support: f64,
    /// Minimum winning minus runner-up support, in (0, 1].
    pub minimum_margin: f64,
    /// Maximum squared candidate-tangent overlap, in [0, 1).
    pub maximum_coupling: f64,
}

/// One candidate's complete accepted local evidence, in canonical axis order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorMatchCandidate {
    /// Oriented axis supplied by the user.
    pub axis: [usize; 2],
    /// Local zero-momentum inertia, electron-mass Bohr squared.
    pub inertia_au: f64,
    /// Squared mass-metric overlaps in original mode order.
    pub mode_overlaps: Vec<f64>,
    /// Complete transitive-group overlap sums.
    pub group_overlaps: Vec<f64>,
    /// Unclipped sum over the complete supplied basis.
    pub captured_fraction: f64,
    /// Winning index into groups.
    pub winning_group: usize,
    /// Winning minus runner-up group support.
    pub margin: f64,
    /// Unique positive original mode; the job refuses nonassignments.
    pub mode: usize,
}

/// One unordered canonical candidate pair, including pairs below the gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorMatchCoupling {
    /// Candidate indices in the canonical evidence list, increasing.
    pub candidates: [usize; 2],
    /// Squared normalized mass-metric tangent overlap.
    pub squared_overlap: f64,
}

/// Correspondence evidence, not a physical independent-rotor certificate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorMatchingBlock {
    /// Unchanged explicit matching controls.
    pub settings: RotorMatchingSpec,
    /// Original unscaled native wavenumbers, including nonpositive modes.
    pub wavenumbers_cm1: Vec<f64>,
    /// Transitive half-open original-mode index groups [start, end).
    pub groups: Vec<[usize; 2]>,
    /// Full individual and group evidence in canonical axis order.
    pub candidates: Vec<RotorMatchCandidate>,
    /// All unordered candidate pairs.
    pub couplings: Vec<RotorMatchCoupling>,
    /// Present only for explicit model-path policy, in original candidate order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_paths: Option<RotorModelPaths>,
}

/// Exact primary-frame source evidence, not approximately realigned scan output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorModelPaths {
    /// Rebuilt electronic derivatives when any source is relaxed; otherwise absent.
    pub reference: Option<RotorMatchingReference>,
    /// One source per canonical matching candidate, before mode reordering.
    pub sources: Vec<RotorModelPathSource>,
}

/// Fresh native analytic-frequency reference used by all relaxed local sources.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorMatchingReference {
    /// Native derivative convention, including reference family.
    pub algorithm: String,
    /// Bitwise checked against the primary molecular electronic energy.
    pub energy_hartree: f64,
    /// Fresh reference SCF iteration count.
    pub iterations: u32,
    /// Exact primary atom-ordered geometry, Bohr.
    pub geometry_bohr: Vec<[f64; 3]>,
    /// Actual isotope masses used for reconstructed modes and path metrics, u.
    pub masses_u: Vec<f64>,
    /// Raw electronic gradient, Hartree/Bohr.
    pub gradient_hartree_per_bohr: Vec<[f64; 3]>,
    /// Raw Cartesian Hessian, Hartree/Bohr squared.
    pub hessian_hartree_per_bohr2: Vec<Vec<f64>>,
}

/// Declared model source; no rigid fallback for an unresolved relaxed path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum RotorModelPathSource {
    /// Native zero-displacement rigid geometry in the primary frame.
    Rigid {
        /// Original oriented axis.
        axis: [usize; 2],
        /// Zero-momentum tangent, Bohr/radian, in atom order.
        tangent: Vec<[f64; 3]>,
        /// Local inertia, electron-mass Bohr squared.
        inertia_au: f64,
    },
    /// Local differentiated constrained stationarity with the model's explicit gates.
    Relaxed {
        /// Original oriented bonded dihedral.
        torsion: [usize; 4],
        /// Full curvature, response and metric evidence.
        analysis: Box<super::relaxed::RotorPathAnalysis>,
    },
}
