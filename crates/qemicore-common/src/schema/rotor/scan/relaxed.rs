//! Explicit constrained-scan controls and retained fresh path evidence.
use serde::{Deserialize, Serialize};

/// All native constrained-RFO controls; no implicit convergence policy.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RotorRelaxationOptimization {
    /// Maximum cycles at each independently seeded point.
    pub max_cycles: usize,
    /// Maximum projected Cartesian force, Hartree/Bohr.
    pub max_force: f64,
    /// RMS projected Cartesian force, Hartree/Bohr.
    pub rms_force: f64,
    /// Maximum last accepted displacement, Bohr.
    pub max_displacement: f64,
    /// RMS last accepted displacement, Bohr.
    pub rms_displacement: f64,
    /// Initial trust radius, Bohr.
    pub trust_radius: f64,
    /// Maximum trust radius, Bohr.
    pub max_trust: f64,
}

/// Optional bounded recovery, not an electronic-error estimate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RotorRelaxationResolution {
    /// Maximum observed uphill step and unresolved predicted descent, Hartree.
    pub energy_tolerance_hartree: f64,
    /// Required reduction factor for both fresh projected force measures.
    pub force_ratio: f64,
    /// Maximum accepted uphill steps per point.
    pub maximum_steps: usize,
}

/// A freshly relaxed, audited source for one independent intrinsic rotor.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RotorRelaxationSpec {
    /// Four distinct bonded atoms; middle atoms equal the oriented scan axis.
    pub torsion: [usize; 4],
    /// Explicit native optimizer controls, fixed across grids.
    pub optimization: RotorRelaxationOptimization,
    /// Omission preserves strict native downhill acceptance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolution: Option<RotorRelaxationResolution>,
    /// Atom-preserving proper-alignment full-turn closure threshold, Bohr.
    pub closure_rmsd_tolerance_bohr: f64,
    /// Grid/primary-reference and shared-point geometry threshold, Bohr.
    pub geometry_tolerance_bohr: f64,
    /// Fresh versus stored source energy threshold, Hartree.
    pub energy_tolerance_hartree: f64,
    /// Fresh versus stored raw-gradient component threshold, Hartree/Bohr.
    pub gradient_tolerance_hartree_per_bohr: f64,
    /// Maximum constrained-stationarity residual, Hartree/Bohr.
    pub stationarity_tolerance_hartree_per_bohr: f64,
    /// Absolute free-curvature floor, Hartree/Bohr squared.
    pub curvature_floor_hartree_per_bohr2: f64,
    /// Relative free-curvature floor, at most one.
    pub relative_curvature_floor: f64,
    /// Relative Lagrangian rigid-Hessian consistency tolerance, at most one.
    pub hessian_tolerance: f64,
    /// Relative zero/full-turn inertia tolerance, at most one.
    pub closure_inertia_tolerance: f64,
}

/// Whole-grid fresh relaxed-source checks; unresolved metrics stay absent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorRelaxedSampling {
    /// Training, midpoint and energy-closure errors, Hartree.
    pub energy_errors_hartree: [f64; 3],
    /// Full-turn atom-preserving aligned RMSD, Bohr.
    pub closure_rmsd_bohr: f64,
    /// Number of points with resolved negative free curvature.
    pub negative_points: usize,
    /// Number of points with unresolved free curvature.
    pub unresolved_points: usize,
    /// Sampled reference/minimum/maximum inertia; absent unless all resolved.
    pub inertias_au: Option<[f64; 3]>,
    /// Sampled relative inertia span; absent unless all resolved.
    pub relative_inertia_span: Option<f64>,
    /// Relative zero/full-turn inertia defect, when both metrics exist.
    pub closure_inertia_error: Option<f64>,
    /// Zero-angle geometry drift from the first relaxed grid, Bohr.
    pub reference_rmsd_bohr: f64,
    /// Adjacent-grid shared-geometry evidence, absent at baseline.
    pub changes: Option<RotorRelaxedGeometryChanges>,
}

/// Exact shared-point comparison, not continuous branch certification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorRelaxedGeometryChanges {
    /// Relative potential coefficient envelope, Hartree.
    pub potential_envelope_hartree: f64,
    /// Largest atom-preserving aligned RMSD over shared samples, Bohr.
    pub maximum_common_rmsd_bohr: f64,
    /// Number of shared geometries compared, including closure.
    pub compared_geometries: usize,
}

/// Retained optional recovery history for a single optimized point.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorRelaxationRecovery {
    /// Exact caller-selected policy.
    pub settings: RotorRelaxationResolution,
    /// Accepted uphill steps, not all optimization iterations.
    pub steps: usize,
    /// Sum of accepted positive energy changes, Hartree.
    pub cumulative_energy_increase_hartree: f64,
    /// Largest accepted positive energy change, Hartree.
    pub maximum_energy_increase_hartree: f64,
}

/// Final optimization evidence, not a retained trial trajectory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorRelaxationEvidence {
    /// Accepted cycles; a stationary seed may use zero.
    pub cycles: usize,
    /// Energy-gradient calls including trials and final audit.
    pub evaluations: usize,
    /// Unrelaxed feasible seed energy, Hartree.
    pub initial_energy_hartree: f64,
    /// Final fresh versus optimizer energy defect, Hartree.
    pub audit_energy_difference_hartree: f64,
    /// Maximum and RMS fresh projected force, Hartree/Bohr.
    pub forces: [f64; 2],
    /// Maximum and RMS final accepted displacement, Bohr.
    pub displacements: [f64; 2],
    /// Absolute wrapped held-coordinate defect, radians.
    pub constraint_error_radians: f64,
    /// Absent unless explicitly requested, even when no uphill step was taken.
    pub recovery: Option<RotorRelaxationRecovery>,
}

/// Zero-total-momentum tangent and local kinetic metric.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorPathMetric {
    /// Atom-ordered tangent, Bohr/radian.
    pub tangent: Vec<[f64; 3]>,
    /// Electron-mass Bohr squared.
    pub inertia_au: f64,
    /// Absolute held-coordinate derivative defect.
    pub coordinate_residual: f64,
    /// Relative projected stationarity-response defect.
    pub response_residual: f64,
}

/// Fresh constrained-curvature and differentiated-stationarity evidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorPathAnalysis {
    /// Absolute held dihedral, radians.
    pub angle_radians: f64,
    /// Constraint multiplier, Hartree/radian.
    pub multiplier: f64,
    /// Maximum constrained stationarity defect, Hartree/Bohr.
    pub stationarity_residual: f64,
    /// Pre-averaging Lagrangian asymmetry, Hartree/Bohr squared.
    pub lagrangian_asymmetry: f64,
    /// Relative rigid-Hessian consistency defect.
    pub rigid_hessian_residual: f64,
    /// Numerical free-curvature resolution floor, Hartree/Bohr squared.
    pub numerical_curvature_floor: f64,
    /// Adopted free-curvature threshold, Hartree/Bohr squared.
    pub curvature_threshold: f64,
    /// All ascending free Cartesian curvatures, Hartree/Bohr squared.
    pub curvatures: Vec<f64>,
    /// Largest normalized free eigensystem residual.
    pub eigen_residual: f64,
    /// Resolved minimum, negative curvature or unresolved softness.
    pub status: String,
    /// Present only for a resolved minimum.
    pub metric: Option<RotorPathMetric>,
}

/// Final relaxed geometry with its independent derivative/path audit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorRelaxedPoint {
    /// Original rigid-seed displacement, radians.
    pub displacement_radians: f64,
    /// Absolute held dihedral target, radians.
    pub target_radians: f64,
    /// Atom-ordered optimized Cartesian coordinates, Bohr.
    pub geometry_bohr: Vec<[f64; 3]>,
    /// Fresh final optimizer gradient, Hartree/Bohr.
    pub gradient_hartree_per_bohr: Vec<[f64; 3]>,
    /// Fresh final optimizer energy, Hartree.
    pub energy_hartree: f64,
    /// Energy relative to the optimized zero-displacement point, Hartree.
    pub relative_energy_hartree: f64,
    /// All retained native optimizer/final-callback evidence.
    pub optimization: RotorRelaxationEvidence,
    /// Independently rebuilt audit energy, Hartree.
    pub audit_energy_hartree: f64,
    /// Audit energy relative to its rebuilt zero-displacement point, Hartree.
    pub audit_relative_energy_hartree: f64,
    /// Absolute audit/source energy defect, Hartree.
    pub audit_energy_difference_hartree: f64,
    /// Maximum audit/source raw-gradient component defect, Hartree/Bohr.
    pub audit_gradient_difference_hartree_per_bohr: f64,
    /// Fresh local curvature/path evidence, not inferred from optimizer success.
    pub analysis: RotorPathAnalysis,
}

/// Complete final source and fresh audit, bound to the enclosing model request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorRelaxedRecord {
    /// Initial relaxed zero-angle geometry, in input atom order, Bohr.
    pub initial_reference_geometry_bohr: Vec<[f64; 3]>,
    /// Initial and final relaxed references aligned to the primary geometry, Bohr.
    pub primary_reference_rmsds_bohr: [f64; 2],
    /// Final training geometries and independent derivative/path evidence.
    pub training: Vec<RotorRelaxedPoint>,
    /// Final independently optimized midpoint evidence.
    pub midpoints: Vec<RotorRelaxedPoint>,
    /// Fresh full-turn optimization and derivative/path audit.
    pub closure: RotorRelaxedPoint,
}
