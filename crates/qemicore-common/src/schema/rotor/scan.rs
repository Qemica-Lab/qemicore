//! Explicit fresh rigid/relaxed scans and complete bounded refinement evidence.
use super::{RotorChanges, RotorThermal, RotorTolerances};
use serde::{Deserialize, Serialize};

pub mod counting;
pub mod matching;
pub mod relaxed;

/// One explicitly assigned independent intrinsic rotor, built from fresh scans.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RotorScanSpec {
    /// Opt-in independently constrained relaxation and fresh derivative audit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relaxation: Option<relaxed::RotorRelaxationSpec>,
    /// Original zero-based positive harmonic mode. Omission requires explicit
    /// rotor_matching controls; with those controls a supplied index is checked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<usize>,
    /// Oriented bridge: the second pivot's fragment rotates right handed.
    pub axis: [usize; 2],
    /// Explicit undirected [atom, atom, order] edges; no bond perception.
    pub bonds: Vec<[usize; 3]>,
    /// Per-atom formal charges; empty means zero, sum must equal molecular charge.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub formal_charges: Vec<i8>,
    /// Three to sixteen increasing odd model grids in the native scan domain.
    pub grids: Vec<usize>,
    /// Potential harmonic count, fixed across grids.
    pub potential_harmonics: usize,
    /// Inertia harmonic count, fixed across grids.
    pub inertia_harmonics: usize,
    /// Explicit divisor compatible with both fitted polynomials. Omission is
    /// allowed only with rotor_counting, which uses full-circle divisor one here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symmetry: Option<u32>,
    /// Training/midpoint/closure potential-fit threshold, Hartree.
    pub fit_tolerance_hartree: f64,
    /// Independent sampled inertia-fit threshold relative to reference inertia.
    pub inertia_fit_tolerance: f64,
    /// Cross-grid potential-envelope and electronic-reference drift limit, Hartree.
    pub potential_tolerance_hartree: f64,
    /// Cross-grid inertia envelope / first reference inertia.
    pub inertia_tolerance: f64,
    /// Three to sixteen increasing angular cutoffs.
    pub cutoffs: Vec<u32>,
    /// First of three independent quadrature grids at each cutoff.
    pub quadrature_points: usize,
    /// Quadrature Hamiltonian-entry and level threshold, Hartree.
    pub quadrature_energy_tolerance_hartree: f64,
    /// Quadrature weighted-overlap entry threshold.
    pub quadrature_overlap_tolerance: f64,
    /// Inner and cross-grid all-observable limits at the job temperature.
    pub tolerances: RotorTolerances,
}

/// One retained fresh reference in source/audit order across executed grids.
/// Relaxed optimizer trial calls have separate per-point count evidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorScanEvaluation {
    /// Total electronic plus nuclear reference energy, Hartree.
    pub energy_hartree: f64,
    /// Iterations taken by the rebuilt native reference.
    pub iterations: u32,
}

/// One source grid's native sampling checks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorSampling {
    /// Training, midpoint and fresh full-turn energy residuals, Hartree.
    pub energy_errors_hartree: [f64; 3],
    /// Sampled reference/minimum/maximum inertia, electron-mass Bohr squared.
    pub inertias_au: [f64; 3],
    /// (Maximum-minimum)/reference, not a constant-inertia approximation.
    pub relative_inertia_span: f64,
}

/// Native sampled inertia-fit and conservative positivity evidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorInertiaFit {
    /// Sampled zero-angle inertia, electron-mass Bohr squared.
    pub reference_inertia_au: f64,
    /// Relative training/midpoint/full-turn-fit/closure errors, independently gated.
    pub relative_errors: [f64; 4],
    /// Fourier triangle lower/upper envelopes, electron-mass Bohr squared.
    pub envelope_au: [f64; 2],
    /// Whether all sampled fit checks passed.
    pub fit_accepted: bool,
    /// Whether the supported positivity/conditioning envelope passed.
    pub envelope_accepted: bool,
}

/// Complete evidence at one angular cutoff.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorScanCutoff {
    /// Executed cutoff.
    pub cutoff: u32,
    /// Explicit quadrature acceptance, separate from cutoff acceptance.
    pub quadrature_status: String,
    /// Three executed quadrature grids.
    pub grids: [usize; 3],
    /// Both interval [overlap-entry, Hamiltonian-entry Eh, all-level Eh] maxima.
    pub quadrature_changes: [[f64; 3]; 2],
    /// Three [generalized residual, normalization error, overlap condition] audits.
    pub algebra: [[f64; 3]; 3],
    /// Ground energy with the potential constant removed, Hartree.
    pub relative_ground_energy_hartree: f64,
    /// Ordinary orthonormal matrix eigenpair residual, Hartree.
    pub eigenpair_residual_hartree: f64,
    /// Changes from previous cutoff, absent at baseline.
    pub changes: Option<RotorChanges>,
    /// Log omitted/retained partition diagnostic, not a total error bound.
    pub log_tail_ratio_bound: f64,
    /// Consecutive accepted cutoff intervals.
    pub stable_intervals: u8,
}

/// Full independent spectral refinement for one accepted source model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorScanSpectrum {
    /// Observed convergence or cutoff exhaustion.
    pub status: String,
    /// Conservative inertia lower/upper envelope.
    pub inertia_bounds_au: [f64; 2],
    /// Triangle envelope of the nonconstant potential, Hartree.
    pub potential_envelope_hartree: f64,
    /// Tail-model kinetic lower scale, Hartree; not an adopted constant inertia.
    pub kinetic_lower_scale_hartree: f64,
    /// All executed cutoffs with quadrature evidence.
    pub history: Vec<RotorScanCutoff>,
    /// Final fitted potential constant, relative to this grid's electronic reference.
    pub potential_offset_hartree: f64,
    /// Final ascending levels with that constant removed, Hartree.
    pub levels_relative_to_offset_hartree: Vec<f64>,
    /// Statistics at the job temperature, relative to this grid's reference.
    pub thermal: RotorThermal,
}

/// Every executed model grid, including failures before eventual convergence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorScanGrid {
    /// Fresh relaxed-source evidence; omitted for legacy rigid sources.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relaxed_sampling: Option<relaxed::RotorRelaxedSampling>,
    /// Training count; there are also this many midpoint samples and one closure.
    pub points: usize,
    /// Rigid sampling evidence; absent for a genuinely relaxed source.
    pub sampling: Option<RotorSampling>,
    /// Source/fit/positivity construction status.
    pub model_status: String,
    /// Fresh native inertia evidence, never invented.
    pub inertia: Option<RotorInertiaFit>,
    /// Absolute reference drift from the first grid, Hartree.
    pub reference_energy_drift_hartree: f64,
    /// Adjacent [potential envelope Eh, relative inertia envelope] differences.
    pub changes: Option<[f64; 2]>,
    /// Complete inner refinement or explicit absence after model rejection.
    pub spectral: Option<RotorScanSpectrum>,
    /// Common-reference adjacent-grid changes at the requested temperature.
    pub thermal_changes: Option<RotorChanges>,
    /// Consecutive joint intervals; success requires two.
    pub stable_intervals: usize,
}

/// One accepted scan-built model and its explicit molecular energy convention.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorScanRecord {
    /// Complete final relaxed source/audit; omitted for legacy rigid sources.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relaxation: Option<relaxed::RotorRelaxedRecord>,
    /// Adopted original mode for matched jobs, separate from the user's request.
    /// Legacy explicitly assigned jobs omit this redundant field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assigned_mode: Option<usize>,
    /// Canonical original request, not a fitted replacement for the request.
    pub request: RotorScanSpec,
    /// Original unscaled frequency removed before harmonic summation.
    pub raw_wavenumber_cm1: f64,
    /// Rigid: every fresh source SCF. Relaxed: fresh derivative-audit references
    /// in grid/training/midpoint/closure order; optimizer call counts are retained
    /// separately in the final relaxed points, not as trial trajectories.
    pub evaluations: Vec<RotorScanEvaluation>,
    /// First sampled electronic reference, Hartree.
    pub initial_reference_energy_hartree: f64,
    /// First complete model's [grid, inertia] is represented by these two fields.
    pub inertia_reference_grid: usize,
    /// First complete sampled zero-angle inertia, electron-mass Bohr squared.
    pub inertia_reference_au: f64,
    /// All executed joint steps.
    pub history: Vec<RotorScanGrid>,
    /// Final sampled electronic reference, Hartree.
    pub final_reference_energy_hartree: f64,
    /// Final sampled reference minus the enclosing job's electronic reference.
    pub reference_shift_hartree: f64,
    /// Final training samples [angle rad, relative energy Eh, inertia au].
    pub training: Vec<[f64; 3]>,
    /// Final independent midpoint samples, in the same units.
    pub midpoints: Vec<[f64; 3]>,
    /// Final fresh full-turn sample, in the same units.
    pub closure: [f64; 3],
    /// Fitted constant relative to the final sampled electronic reference, Hartree.
    pub potential_offset_hartree: f64,
    /// Final cosine/sine potential coefficients, Hartree.
    pub potential_coefficients_hartree: Vec<[f64; 2]>,
    /// Fitted inertia Fourier constant, not a mean-inertia operator substitution.
    pub inertia_mean_au: f64,
    /// Final cosine/sine inertia coefficients, electron-mass Bohr squared.
    pub inertia_coefficients_au: Vec<[f64; 2]>,
    /// Final thermal values shifted to the enclosing job reference.
    pub thermal: RotorThermal,
}

/// Distinct scan-derived corrections; not calibrated physical thermochemistry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RotorScanBlock {
    /// Adopted complete-group counting with fresh model-correspondence evidence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub counting: Option<counting::RotorCountingBlock>,
    /// Full native correspondence evidence for opt-in matched jobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matching: Option<matching::RotorMatchingBlock>,
    /// Versioned job convention.
    pub method: String,
    /// Explicit methodological limitations.
    pub model_note: String,
    /// Same native analytic-reference algorithm used for every scan point.
    pub reference_algorithm: String,
    /// Primary molecular reference used by all corrected energy values.
    pub molecular_reference_energy_hartree: f64,
    /// Actual isotope/default masses used by the scans, in input order.
    pub masses_u: Vec<f64>,
    /// Separately capped electronic callback quote, included in job admission.
    pub callback_workspace_bytes: u64,
    /// Remaining harmonic ZPE plus shifted torsional ground energies, Hartree.
    pub ground_energy_correction_hartree: f64,
    /// Sum of torsional entropies, Hartree/K.
    pub entropy_torsional_hartree_per_kelvin: f64,
    /// Accepted models, in original mode order.
    pub records: Vec<RotorScanRecord>,
}
