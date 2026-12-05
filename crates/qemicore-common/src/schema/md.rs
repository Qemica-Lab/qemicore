//! Born–Oppenheimer molecular dynamics as a sampling tool: the request
//! block `task.md` of `task.prop = "md"` and the result block
//! `CalcResult::md`.
//!
//! Plain strings and numbers only: this crate sits below `qemicore_opt::md`
//! and cannot name its types. The job layer maps the block onto
//! `md::Settings` and copies the trajectory back field by field.
//!
//! Both blocks are additive: absent, key and all, from every document that
//! does not ask for `task.prop = "md"`, so no other run id or result moves.

use serde::{Deserialize, Serialize};

use super::error_term::ErrorTerm;

/// Controls of `task.prop = "md"`. Every member is optional; the resolved
/// values are written back.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MdSpec {
    /// Steps after the initial evaluation. `100` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<usize>,
    /// Time step, femtoseconds. `0.5` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dt_fs: Option<f64>,
    /// `"nve"` (velocity Verlet, the default), `"langevin"` (BAOAB) or
    /// `"bussi"` (stochastic velocity rescaling).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermostat: Option<String>,
    /// Initial Maxwell–Boltzmann and thermostat temperature, kelvin.
    /// `300` when absent; zero starts from rest (NVE only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature_k: Option<f64>,
    /// Seed of the velocity and thermostat stream: the job's `rng_seed`
    /// when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Steps between stored frames; frame 0 is always stored. `10` when
    /// absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stride: Option<usize>,
    /// Langevin friction, inverse femtoseconds; read by `"langevin"` only.
    /// `0.01` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub friction_per_fs: Option<f64>,
    /// Bussi relaxation time, femtoseconds; read by `"bussi"` only. `100`
    /// when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_constant_fs: Option<f64>,
    /// Record the SCF dipole (nuclear term included, about the coordinate
    /// origin) at every step, from the same SCF as the gradient, and report
    /// the series. Written back only when true; `ir` implies it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dipoles: Option<bool>,
    /// Start from these velocities, one per atom, in bohr per atomic unit of
    /// time, instead of drawing them at `temperature_k`: a continuation.
    /// They are used unchanged — no rigid motion is removed and nothing is
    /// rescaled. Written back when given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub velocities: Option<Vec<[f64; 3]>>,
    /// Report the positions and velocities the trajectory ended with
    /// (`md.final_state`), which a continuation starts from. Written back
    /// only when true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_state: Option<bool>,
    /// How the SCF of each step starts: `"guess"` (the job's configured
    /// guess at every step, the default) or `"previous"` (the occupied
    /// orbitals the step before converged to, re-orthonormalized in the new
    /// geometry's metric). Analytic RHF and UHF gradients only. Written back
    /// only when `"previous"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scf_start: Option<String>,
    /// Where the decorrelated sample (`md.samples`) starts: `"fraction"`
    /// (the first fifth of the stored frames is discarded, the default) or
    /// `"auto"` (the start that leaves the most statistically independent
    /// frames, never fewer than the default's; `md.samples.discarded` says
    /// which). Changes only the sample, not the trajectory. Written back
    /// only when `"auto"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub equilibration: Option<String>,
    /// Bond lengths held fixed along the trajectory: `"h-bonds"` holds every
    /// bond between a hydrogen and a heavier atom at its starting length
    /// (RATTLE), which removes the fastest vibrations and allows a time
    /// step several times longer. `md.constraints` lists the pairs.
    /// `"nve"` and `"bussi"` only. Absent or `"none"`, nothing is held.
    /// Written back only when `"h-bonds"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constraints: Option<String>,
    /// The infrared spectrum of the dipole series. Absent, not computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ir: Option<MdInfraredSpec>,
}

/// The infrared spectrum of an MD job's dipole series (`task.md.ir`):
/// the Fourier transform of the dipole-derivative autocorrelation. Every
/// member resolves to the library's default and is written back.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MdInfraredSpec {
    /// Taper of the autocorrelation: `"hann"` (the default) or
    /// `"rectangular"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<String>,
    /// Maximum lag as a fraction of the series, in (0, 1). Default 0.5.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_lag_fraction: Option<f64>,
    /// Zero-padding factor of the cosine transform, at least 1. Default 8.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub padding: Option<usize>,
    /// `"none"` (the classical line shape, the default) or `"harmonic"`
    /// (`βħω/(1 − e^{−βħω})`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantum_correction: Option<String>,
    /// Consecutive blocks for the standard error of each peak position;
    /// 1 means none. Default 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocks: Option<usize>,
    /// Highest wavenumber reported, cm⁻¹ (capped at the Nyquist limit).
    /// Default 4500.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_wavenumber: Option<f64>,
    /// Lowest wavenumber searched for peaks, cm⁻¹. Default 50.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_wavenumber: Option<f64>,
    /// Peak threshold relative to the strongest point. Default 0.02.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_threshold: Option<f64>,
    /// Reference band positions to compare with (harmonic, VPT2 or
    /// experiment, copied from another result); absent, no comparison. An
    /// MD job computes no frequencies of its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<Vec<MdReferenceBand>>,
    /// Largest distance, cm⁻¹, at which a peak is matched to a reference
    /// band. Default 100; refused without `reference`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub match_tolerance: Option<f64>,
}

/// A reference band of an MD spectrum comparison.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MdReferenceBand {
    /// Label carried into the comparison.
    pub label: String,
    /// Position, cm⁻¹.
    pub wavenumber: f64,
}

/// One peak of an MD infrared spectrum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct MdPeak {
    /// Interpolated position, cm⁻¹.
    pub wavenumber: f64,
    /// Height relative to the strongest point.
    pub height: f64,
    /// Full width at half maximum, cm⁻¹.
    pub fwhm: f64,
    /// Standard error of the position over blocks, cm⁻¹.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma: Option<f64>,
    /// Blocks the band was found in.
    pub blocks_found: usize,
}

/// The gap between an MD peak and a reference band.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct MdBandGap {
    /// The reference band's label.
    pub label: String,
    /// Reference position, cm⁻¹.
    pub reference: f64,
    /// Matched MD peak, cm⁻¹.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub md: Option<f64>,
    /// `md − reference`, cm⁻¹.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gap: Option<f64>,
    /// The MD peak's standard error, cm⁻¹.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma: Option<f64>,
    /// The spectrum's natural resolution, cm⁻¹.
    pub resolution: f64,
}

/// The infrared spectrum of an MD job (`md.infrared`). Intensities are
/// normalized to a maximum of one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct MdInfrared {
    /// The resolved settings.
    pub settings: MdInfraredSpec,
    /// Wavenumber grid, cm⁻¹, from zero.
    pub wavenumbers: Vec<f64>,
    /// Intensity on that grid.
    pub intensity: Vec<f64>,
    /// Bands, ascending.
    pub peaks: Vec<MdPeak>,
    /// Natural resolution `1/(c L Δt)`, cm⁻¹.
    pub resolution: f64,
    /// Nyquist limit `1/(2 c Δt)`, cm⁻¹.
    pub nyquist: f64,
    /// Samples used.
    pub samples: usize,
    /// Maximum lag, samples.
    pub max_lag: usize,
    /// The comparison with the reference bands, when asked.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub comparison: Vec<MdBandGap>,
    /// Each matched gap as a signed heuristic method-error term on the
    /// reference transition energy, Hartree; classical MD carries its own
    /// known bias (no zero-point energy).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub terms: Vec<ErrorTerm>,
}

/// One stored frame of a trajectory. Positions in Bohr, energies in
/// Hartree, gradients in Hartree/Bohr.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct MdFrame {
    /// Step index; 0 is the initial structure.
    pub step: usize,
    /// Simulated time, femtoseconds.
    pub time_fs: f64,
    /// Cartesian positions, input atom order.
    pub positions: Vec<[f64; 3]>,
    /// The energy gradient at these positions.
    pub gradient: Vec<[f64; 3]>,
    /// Potential energy.
    pub potential: f64,
    /// Kinetic energy of the nuclei.
    pub kinetic: f64,
    /// Instantaneous temperature, kelvin.
    pub temperature_k: f64,
    /// `U + K − heat`, the conserved quantity of every ensemble.
    pub conserved: f64,
}

/// The decorrelated sample drawn from a trajectory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct MdSamples {
    /// Steps of the frames kept, one statistical inefficiency apart.
    pub steps: Vec<usize>,
    /// Spacing in stored frames.
    pub interval: usize,
    /// Integrated autocorrelation time of the potential energy, fs.
    pub correlation_time_fs: f64,
    /// Mean potential energy of the retained frames, Hartree.
    pub mean_potential: f64,
    /// Its blocking standard error, Hartree.
    pub standard_error: f64,
    /// Stored frames discarded from the start as equilibration, when
    /// `task.md.equilibration = "auto"` chose it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discarded: Option<usize>,
}

/// What a finished run says about its own reliability.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct MdDiagnostics {
    /// Linear drift of the conserved quantity, Hartree per picosecond.
    pub drift_per_ps: f64,
    /// Largest excursion of the conserved quantity from its start, Hartree.
    pub max_deviation: f64,
    /// RMS fluctuation of the conserved quantity, Hartree.
    pub rms_fluctuation: f64,
    /// Mean instantaneous temperature, kelvin.
    pub mean_temperature_k: f64,
    /// Standard deviation of the instantaneous temperature, kelvin.
    pub temperature_std_k: f64,
    /// The canonical-ensemble expectation of that deviation, when the
    /// ensemble is canonical.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canonical_temperature_std_k: Option<f64>,
    /// Bound on the energy unconverged forces injected, Hartree.
    pub force_work_bound: f64,
    /// Largest force-error estimate a gradient evaluation returned,
    /// Hartree/Bohr.
    pub max_gradient_error: f64,
    /// The diagnostics as error terms on the mean potential energy.
    pub terms: Vec<ErrorTerm>,
}

/// What a `task.prop = "md"` job computed (`CalcResult::md`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct MdResult {
    /// `"nve"`, `"langevin"` or `"bussi"`.
    pub thermostat: String,
    /// Friction (Langevin, fs⁻¹) or relaxation time (Bussi, fs); absent for
    /// NVE.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermostat_parameter: Option<f64>,
    /// Target temperature, kelvin.
    pub temperature_k: f64,
    /// Time step, fs.
    pub dt_fs: f64,
    /// Steps taken after the initial evaluation.
    pub steps: usize,
    /// Steps between stored frames.
    pub stride: usize,
    /// The seed of the random stream.
    pub seed: u64,
    /// Rigid motions removed: `"isolated"`, `"periodic"` or `"external"`.
    pub invariance: String,
    /// Degrees of freedom the temperature divides by.
    pub degrees_of_freedom: usize,
    /// Masses used, unified atomic mass units.
    pub masses_u: Vec<f64>,
    /// The pairs of atoms (indices in input order) whose distance was held
    /// at its starting value, when `task.md.constraints` asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constraints: Option<Vec<[usize; 2]>>,
    /// Gradient evaluations made.
    pub evaluations: usize,
    /// The force error each evaluation claimed, Hartree/Bohr: the SCF
    /// convergence threshold, stated as the source's estimate.
    pub gradient_error: f64,
    /// Stored frames, frame 0 first.
    pub frames: Vec<MdFrame>,
    /// The decorrelated sample; absent when the run is too short for the
    /// blocking analysis (the reason is in `warnings`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub samples: Option<MdSamples>,
    /// Integration and sampling diagnostics.
    pub diagnostics: MdDiagnostics,
    /// Conditions to read before using the frames, verbatim.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// The dipole at every evaluation (one per step), e·bohr, when
    /// `task.md.dipoles` or `task.md.ir` asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dipoles: Option<Vec<[f64; 3]>>,
    /// The infrared spectrum, when `task.md.ir` asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub infrared: Option<Box<MdInfrared>>,
    /// What the SCFs of the trajectory cost, when `task.md.scf_start` is
    /// `"previous"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scf: Option<MdScf>,
    /// Where the trajectory ended, when `task.md.final_state` asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_state: Option<MdFinalState>,
}

/// The state a trajectory ended in (`task.md.final_state`): what a
/// continuation starts from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct MdFinalState {
    /// Positions after the last step, bohr, in the input's atom order.
    pub positions: Vec<[f64; 3]>,
    /// Velocities after the last step, bohr per atomic unit of time.
    pub velocities: Vec<[f64; 3]>,
    /// Simulated time of the last step, fs.
    pub time_fs: f64,
}

/// The SCFs of a trajectory whose steps start from the previous step's
/// orbitals (`task.md.scf_start = "previous"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct MdScf {
    /// `"previous"`.
    pub start: String,
    /// SCF iterations of the first evaluation, started from the job's guess.
    pub first_iterations: u32,
    /// SCF iterations summed over every later evaluation.
    pub later_iterations: u64,
    /// Later evaluations.
    pub later_evaluations: usize,
}
