//! Strict supplied-density periodic jobs and additive population results.
use crate::units::{Energy, Length};
use serde::{Deserialize, Serialize};

pub mod convergence;

/// Caller-asserted density/reference-charge convention, not a core correction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum Convention {
    /// All electrons and explicit nuclear reference charges.
    AllElectron,
    /// Valence density and explicit ionic-core reference charges.
    ValenceOnly,
}

/// Complex, column-major density matrices in the declared native mode order.
/// Each pair is [real, imaginary]; both channels require exact Hermiticity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Density {
    /// Spin-summed input, without an inferred spin channel.
    Total {
        /// Complete square matrix, column major.
        matrix: Vec<[f64; 2]>,
    },
    /// Separate nonnegative sampled electron channels.
    Collinear {
        /// Alpha matrix, column major.
        alpha: Vec<[f64; 2]>,
        /// Beta matrix, column major.
        beta: Vec<[f64; 2]>,
    },
}

/// All controls are explicit; the workflow never creates a periodic SCF density.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "PeriodicBaderSpec"))]
#[serde(deny_unknown_fields)]
pub struct Spec {
    /// Inclusive Gamma-point kinetic cutoff in Hartree.
    pub cutoff: Energy,
    /// Complete ordered native Fourier indices; binds every matrix row/column.
    pub modes: Vec<[i64; 3]>,
    /// Supplied complex density matrices, not occupations or orbitals.
    pub density: Density,
    /// Sample origin in Cartesian Bohr coordinates.
    pub origin: [Length; 3],
    /// Samples along each ordered input lattice axis; no endpoints repeated.
    pub counts: [usize; 3],
    /// Every maximum sample must lie in one unique closed site ball.
    pub association_radius: Length,
    /// Meaning asserted for the density and explicit cell.charges_e references.
    pub convention: Convention,
    /// Opt-in fixed-cell spacing/phase stability; absence keeps the fixed grid.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convergence: Option<convergence::Spec>,
}

/// Complete association evidence, not a chemical-topology certificate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Basin {
    /// Smallest flat maximum-plateau index.
    pub representative: usize,
    /// Representative Cartesian sample position.
    pub position_bohr: [Length; 3],
    /// Number of samples in the maximum plateau.
    pub maximum_points: usize,
    /// Maximum sampled electron density in electrons/Bohr cubed.
    pub maximum_density: f64,
    /// Integrated electrons, without normalization.
    pub electrons: f64,
    /// Integrated volume in Bohr cubed.
    pub volume_bohr3: f64,
    /// Integrated alpha minus beta, when supplied.
    pub spin: Option<f64>,
    /// Uniquely assigned input-site index, absent on every ambiguity.
    pub site: Option<usize>,
    /// Number of maximum samples inspected.
    pub checked_points: usize,
    /// Maximum samples outside all site radii.
    pub outside_points: usize,
    /// Maximum samples inside at least two site radii.
    pub overlapping_points: usize,
    /// Individually unique maximum samples disagree on site identity.
    pub inconsistent_sites: bool,
    /// Multiple otherwise unique maxima select this same site.
    pub multiple_maxima: bool,
}

/// Supplied-state periodic result; energies and SCF data are not fabricated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "json-schema", schemars(rename = "PeriodicBaderReport"))]
pub struct Report {
    /// Workflow/density convention version.
    pub method: String,
    /// Native periodic partition and association composition version.
    pub population_method: String,
    /// Original calculation crystal identity.
    pub crystal_hash: String,
    /// Native basis identity including cell, cutoff and complete mode order.
    pub basis_hash: String,
    /// Identity of the explicit density controls and matrices.
    pub density_hash: String,
    /// Native kinetic cutoff in Hartree.
    pub cutoff: Energy,
    /// Complete ordered basis modes.
    pub modes: Vec<[i64; 3]>,
    /// Spin input policy: total or collinear.
    pub density_kind: String,
    /// Caller-asserted all-electron versus valence-only interpretation.
    pub convention: Convention,
    /// Explicit reference charges, in ordered input-site order.
    pub reference_charges_e: Vec<f64>,
    /// Cartesian sample origin in Bohr.
    pub origin_bohr: [Length; 3],
    /// Ordered step-vector lengths in Bohr (Cartesian spacing for legacy grids).
    pub spacing_bohr: [Length; 3],
    /// Actual ordered floating-point period-vector lengths.
    pub grid_cell_lengths_bohr: [Length; 3],
    /// Explicit native geometry for the Bravais route; omitted for legacy orthogonal jobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bravais: Option<BravaisGeometry>,
    /// Ordered sample dimensions; third axis fastest.
    pub counts: [usize; 3],
    /// Association radius, not a basin radius or physical cutoff.
    pub association_radius_bohr: Length,
    /// Every native basin; no dropping or merging to fit the report ceiling.
    pub basins: Vec<Basin>,
    /// Unique basin per site; absent for missing/conflicting assignments.
    pub site_basins: Vec<Option<usize>>,
    /// Explicit reference charge minus assigned electrons; null if unassigned.
    pub charges_e: Vec<Option<f64>>,
    /// Assigned alpha-minus-beta populations, if supplied.
    pub spins: Option<Vec<Option<f64>>>,
    /// Direct grid electron integral.
    pub electrons: f64,
    /// Trace of the supplied total density in the orthonormal basis.
    pub density_trace: f64,
    /// Grid integral minus supplied trace; diagnostic, not a certified error.
    pub electron_difference: f64,
    /// Direct grid spin integral, if supplied.
    pub spin: Option<f64>,
    /// Alpha trace minus beta trace, if supplied.
    pub spin_trace: Option<f64>,
    /// Sum of supplied reference charges minus grid electrons.
    pub cell_charge_e: f64,
    /// Electron population retained in all unresolved basins.
    pub unassigned_electrons: f64,
    /// Basin electron sum minus grid integral.
    pub partition_difference: f64,
    /// Basin volume sum minus grid volume.
    pub volume_difference_bohr3: f64,
    /// Basin spin sum minus grid spin integral, if supplied.
    pub spin_partition_difference: Option<f64>,
    /// Explicit limits of the supplied-density interpretation.
    pub model: String,
    /// Complete numerical-stability evidence; no SCF/physical certificate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convergence: Option<convergence::Info>,
}

/// Complete finite-precision face convention for a regular Bravais sample grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BravaisGeometry {
    /// Native bounded Voronoi construction/resolution version.
    pub method: String,
    /// Native weighted flux and plateau convention.
    pub partition_method: String,
    /// Native actual-cell image and maximum association convention.
    pub association_method: String,
    /// Actual ordered Cartesian sample-step vectors in Bohr.
    pub steps_bohr: [[Length; 3]; 3],
    /// Actual ordered Cartesian period vectors in Bohr.
    pub cell_vectors_bohr: [[Length; 3]; 3],
    /// Both orientations of every resolved sample-lattice face, in native order.
    pub faces: Vec<Face>,
    /// Sample-cell finite-precision checks, not a certified error bound.
    pub sample_diagnostics: GeometryDiagnostics,
    /// Period-cell checks used by site-image association, not a certified bound.
    pub cell_diagnostics: GeometryDiagnostics,
}

/// Oriented Voronoi flux face; images are not deduplicated by wrapped grid index.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Face {
    /// Exact integer offset along the original ordered sample axes.
    pub offset: [i64; 3],
    /// Distance between adjacent sample centres, in Bohr.
    pub distance_bohr: Length,
    /// Shared face area in Bohr squared.
    pub area_bohr2: f64,
}

/// Native geometric reconstruction diagnostics with explicit resolution policy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GeometryDiagnostics {
    /// Complete candidate bounding-box count; zero for analytic orthogonal geometry.
    pub candidates: usize,
    /// Face pairs below resolution, including exact empty/edge/vertex contacts.
    pub unresolved_contacts: usize,
    /// Relative reconstructed-volume residual.
    pub volume_residual: f64,
    /// Maximum normalized divergence/metric residual.
    pub metric_residual: f64,
}
