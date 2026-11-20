//! The opt-in members of an anharmonic job (`engine.anharmonic`) beyond
//! VPT2, GVPT2 and VCI, and the sub-blocks they add to its result
//! (`anharmonic`).
//!
//! Each control is absent by default, and absent it changes nothing: the job
//! keeps the document, the identity and the numbers it had. Present, the job
//! writes it back with every default spelled out. The methods are those of
//! `qemicore_opt::anharmonic`: `intensity` (anharmonic infrared intensities
//! from the SCF dipole at every displaced geometry), `resonance` (Fermi
//! coefficient test, Darling–Dennison resonances, second-order polyad
//! couplings), `hdcpt2` (threshold-free DCPT2 and HDCPT2), `selected_vci`
//! (heat-bath selected VCI with its second-order correction per state),
//! `ensemble` (the resonance-threshold ensemble with escalation), `hybrid`
//! (cubic and quartic constants from a second, lower level) and `partition`
//! (primary, auxiliary and spectator modes).
//!
//! Mode indices are zero-based positions in the job's harmonic wavenumbers,
//! ascending, as `anharmonic.harmonic` lists them. Wavenumbers are cm⁻¹,
//! intensities km/mol, transition moments e·bohr.

use serde::{Deserialize, Serialize};

use super::result::{Gvpt2Candidate, Gvpt2Level, VciContribution};

/// Anharmonic infrared intensities (`engine.anharmonic.intensities`).
///
/// Presence makes the job compute the SCF dipole (nuclear term included,
/// about the coordinate origin, which every displaced geometry shares) at
/// every displaced geometry of the force field, from the same SCF as the
/// gradient, and the second-order transition moments on the
/// resonance-treated levels of `engine.anharmonic.resonances` (the GVPT2
/// settings alone when that block is absent).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AnharmonicIntensitySpec {
    /// Largest total quanta of a reported band: 1 fundamentals, 2 adds
    /// overtones and two-quanta combinations, 3 three-quanta bands. Default 2.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_quanta: Option<u32>,
}

/// The full resonance treatment (`engine.anharmonic.resonances`).
///
/// The Fermi window, two-level threshold and treatment are those of
/// `engine.anharmonic.gvpt2` (its defaults when that block is absent); this
/// block adds the intensity-oriented tests. With every member off the levels
/// are GVPT2's to the bit.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AnharmonicResonanceSpec {
    /// `"none"` (every addition off unless set below) or `"literature"` (the
    /// Yang–Bloino protocol: Fermi coefficient test at 0.4 and 1–1 and 2–2
    /// Darling–Dennison detection at their defaults). Members set beside it
    /// override it. Resolved into the members and not written back.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    /// Also treat a Fermi candidate whose first-order coefficient `|W/Δ|`
    /// reaches this. Absent: the coefficient test is off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fermi_coefficient: Option<f64>,
    /// Detect and treat Darling–Dennison resonances. Absent: off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub darling_dennison: Option<DarlingDennisonSpec>,
    /// Couple every pair of polyad states at second order (VPT2+K). Default
    /// false.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub second_order_couplings: Option<bool>,
}

/// Darling–Dennison detection thresholds; each defaults to the library's.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DarlingDennisonSpec {
    /// Largest `|ω_i − ω_j|` of a 1–1 candidate, cm⁻¹. Default 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_detuning_11: Option<f64>,
    /// Smallest `|K|` of a treated 1–1 candidate, cm⁻¹. Default 10.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_coupling_11: Option<f64>,
    /// Also treat a 1–1 candidate whose `|K|/Δ²` (cm) reaches this. Absent: off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_weighted_11: Option<f64>,
    /// Also treat a 1–1 candidate whose `|K/Δ|` reaches this. Absent: off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coefficient_11: Option<f64>,
    /// Largest `|2ω_i − 2ω_j|` of a 2–2 candidate, cm⁻¹. Default 100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_detuning_22: Option<f64>,
    /// Smallest `|K|` of a treated 2–2 candidate, cm⁻¹. Default 10.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_coupling_22: Option<f64>,
}

/// Threshold-free second-order levels (`engine.anharmonic.threshold_free`),
/// the smooth choice for zero-point energies and thermochemistry.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ThresholdFreeSpec {
    /// `"hdcpt2"` (the default: the switched mixture, with the switch of
    /// Piccardo, Bloino and Barone 2015, eq 73) or `"dcpt2"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
    /// `α` of the HDCPT2 switch, cm². Default 1. Refused with `dcpt2`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f64>,
    /// `β` of the HDCPT2 switch, cm⁻². Default 5e5. Refused with `dcpt2`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beta: Option<f64>,
}

/// Heat-bath selected VCI on the job's Watson Hamiltonian
/// (`engine.anharmonic.selected_vci`), beside the dense VCI.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SelectedVciSpec {
    /// Lowest states reported. Default 8.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub states: Option<u32>,
    /// Selection threshold `ε₁`, cm⁻¹. Default 2.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection_threshold: Option<f64>,
    /// Perturber threshold `ε₂`, cm⁻¹, at most `ε₁`. Default 0.1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pt2_threshold: Option<f64>,
    /// Largest variational space. Default 1 000 000.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_configurations: Option<u32>,
    /// Largest number of select–diagonalise cycles. Default 50.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<u32>,
    /// Block by force-field parity, dropping monomials at or below this
    /// magnitude (cm⁻¹). Absent: one block.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symmetry_tolerance: Option<f64>,
}

/// The resonance-threshold ensemble (`engine.anharmonic.ensemble`).
///
/// Its reference is the GVPT2 of `engine.anharmonic.resonances` when that
/// block is present, else the literature protocol.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ResonanceEnsembleSpec {
    /// Fermi two-level thresholds, cm⁻¹. Default `[0.1, 0.3, 1, 3, 10]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub martin_grid: Option<Vec<f64>>,
    /// Darling–Dennison minimum couplings, cm⁻¹. Default `[1, 3, 10, 30, 50]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dd_grid: Option<Vec<f64>>,
    /// Fermi coefficient thresholds, `null` for the test off. Default
    /// `[null, 0.1, 0.3, 0.5]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coefficient_grid: Option<Vec<Option<f64>>>,
    /// Add VPT2, DVPT2, DCPT2 and HDCPT2 as members. Default true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variants: Option<bool>,
    /// 1 fundamentals; 2 adds overtones and combinations. Default 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_quanta: Option<u32>,
    /// Frequency spread above which a band escalates, cm⁻¹. Default 5.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_tolerance: Option<f64>,
    /// Relative intensity spread above which a band escalates. Default 0.5.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intensity_tolerance: Option<f64>,
    /// Intensity floor of the relative spread, km/mol. Default 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intensity_floor: Option<f64>,
    /// Leading polyad weight below which a band escalates. Default 0.8.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_weight: Option<f64>,
    /// How unstable bands escalate to a local selected VCI.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub escalation: Option<EnsembleEscalationSpec>,
}

/// Escalation of unstable ensemble bands.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct EnsembleEscalationSpec {
    /// Escalate at all. Default true; false reports unstable bands
    /// unescalated, and no other member may be set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    /// Coupler modes added to a polyad's modes. Default 2.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub couplers: Option<u32>,
    /// Smallest `max_i |φ_iiτ|/ω_τ` of a coupler. Default 0.02.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_coupling: Option<f64>,
    /// Largest number of local modes. Default 8.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_modes: Option<u32>,
    /// Oscillator levels per local mode. Default 10.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub levels: Option<u32>,
    /// Local selected VCI `ε₁`, cm⁻¹. Default 0.5.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection_threshold: Option<f64>,
    /// Local selected VCI `ε₂`, cm⁻¹. Default 0.01.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pt2_threshold: Option<f64>,
}

/// A hybrid-level force field (`engine.anharmonic.hybrid`): the harmonic part
/// from the job's level, the cubic and quartic constants (and dipole
/// derivatives) from this lower one, combined after a Duschinsky check that
/// the two levels' modes are the same motions.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HybridLevelSpec {
    /// Method of the lower level. Absent: the job's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
    /// Functional of the lower level; `""` for Hartree–Fock. Absent: the job's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub functional: Option<String>,
    /// Basis set of the lower level. Absent: the job's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis: Option<String>,
    /// The lower level's own stationary geometry (same atoms, same order),
    /// in any format `mol.geom` accepts. Absent: the job's geometry, which
    /// must then be stationary at the lower level too.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geom: Option<String>,
    /// Matched overlap `J²` below which a mode pair is reported. Default 0.9.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warn_overlap: Option<f64>,
    /// Matched overlap `J²` below which the combination is refused. Default 0.7.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_overlap: Option<f64>,
    /// Keep the lower level's mass-weighted derivatives (rescale by the
    /// frequency ratio). Default true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rescale: Option<bool>,
}

/// A mode-partitioned force field (`engine.anharmonic.partition`): only the
/// displaced geometries the primary and auxiliary modes need are evaluated;
/// spectator modes stay harmonic.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ModePartitionSpec {
    /// Primary (target) modes, zero-based; at least one.
    pub primary: Vec<u32>,
    /// Auxiliary modes, zero-based. Absent: chosen automatically from the
    /// primary stencil by `auxiliary_threshold`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auxiliary: Option<Vec<u32>>,
    /// Smallest `max_p |φ_ppτ|/ω_τ` of an automatic auxiliary. Default 0.02.
    /// Refused beside `auxiliary`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auxiliary_threshold: Option<f64>,
}

/// One band of an anharmonic infrared spectrum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct AnharmonicBandInfo {
    /// Quanta of the upper state's label.
    pub quanta: Vec<usize>,
    /// Band origin above the ground state, cm⁻¹.
    pub energy: f64,
    /// `Σ n_i ω_i`, cm⁻¹.
    pub harmonic_energy: f64,
    /// `⟨0|μ|n⟩` through second order, e·bohr.
    pub transition_moment: [f64; 3],
    /// Integrated absorption, km/mol.
    pub intensity: f64,
    /// Double-harmonic intensity of a fundamental, km/mol.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub harmonic_intensity: Option<f64>,
    /// The polyad states of the level.
    pub polyad: Vec<Vec<usize>>,
    /// Weights of the level's eigenvector on them.
    pub weights: Vec<f64>,
}

/// Anharmonic infrared intensities (`anharmonic.intensities`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct AnharmonicIntensityInfo {
    /// `flag` (VPT2), `deperturbed` (DVPT2) or `variational` (GVPT2).
    pub treatment: String,
    /// Largest total quanta reported.
    pub max_quanta: usize,
    /// Origin of the dipoles, bohr: fixed for every displaced geometry.
    pub dipole_origin_bohr: [f64; 3],
    /// Largest spread between routes to one dipole derivative, e·bohr.
    pub dipole_asymmetry: f64,
    /// Dipole third derivatives with three distinct indices not determined.
    pub omitted_three_distinct: usize,
    /// Statements a reader must see beside the numbers.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub caveats: Vec<String>,
    /// Every band, by total quanta.
    pub bands: Vec<AnharmonicBandInfo>,
}

/// A Fermi candidate of the full resonance treatment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct FermiCandidateInfo {
    /// The candidate as GVPT2 reports it; `treated` when either test passes.
    pub candidate: Gvpt2Candidate,
    /// `|W/Δ|`; absent at zero detuning, where it is infinite.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coefficient: Option<f64>,
    /// Whether the two-level test passes.
    pub by_two_level: bool,
    /// Whether the coefficient test passes.
    pub by_coefficient: bool,
}

/// A Darling–Dennison candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DarlingDennisonInfo {
    /// `"1-1"` or `"2-2"`.
    pub kind: String,
    /// `[i, j]`, `i < j`.
    pub modes: [usize; 2],
    /// `ω_i − ω_j` (1–1) or `2ω_i − 2ω_j` (2–2), cm⁻¹.
    pub detuning: f64,
    /// The Van Vleck coupling `K`, cm⁻¹.
    pub coupling: f64,
    /// `|K/Δ|`; absent at zero detuning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coefficient: Option<f64>,
    /// `|K|/Δ²`, cm; absent at zero detuning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weighted: Option<f64>,
    /// Whether a test passed and the coupling entered the polyads.
    pub treated: bool,
}

/// Second-order levels with the full resonance treatment
/// (`anharmonic.resonances`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ResonanceTreatmentInfo {
    /// `flag`, `deperturbed` or `variational`, for every class.
    pub treatment: String,
    /// The coefficient threshold, when the test was on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fermi_coefficient: Option<f64>,
    /// Whether Darling–Dennison detection was on.
    pub darling_dennison_detection: bool,
    /// Whether every pair of polyad states was coupled at second order.
    pub second_order_couplings: bool,
    /// Every Fermi candidate inside the window.
    pub fermi: Vec<FermiCandidateInfo>,
    /// Every Darling–Dennison candidate inside its window.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub darling_dennison: Vec<DarlingDennisonInfo>,
    /// `x_ij`, row by row, with the treated Fermi denominators removed.
    pub anharmonic_constants: Vec<Vec<f64>>,
    /// The fundamental of each mode.
    pub fundamentals: Vec<Gvpt2Level>,
    /// Second-order zero-point energy, cm⁻¹.
    pub zero_point_energy: f64,
}

/// One resonance-prone term of a threshold-free scheme.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ReplacedTermInfo {
    /// The constant `x_ij` it belongs to, `i ≤ j`.
    pub constant: [usize; 2],
    /// `[a, b, c]` of `D = ω_a + ω_b − ω_c`.
    pub denominator_modes: [usize; 3],
    /// `D`, cm⁻¹.
    pub denominator: f64,
    /// The plain second-order value `N/D`, cm⁻¹; absent at `D = 0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vpt2: Option<f64>,
    /// The two-level value, cm⁻¹.
    pub dcpt2: f64,
    /// The switch `Λ` (1 keeps the VPT2 term, 0 the two-level one).
    pub lambda: f64,
    /// The value used, cm⁻¹.
    pub used: f64,
}

/// Threshold-free second-order levels (`anharmonic.threshold_free`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ThresholdFreeInfo {
    /// `hdcpt2` or `dcpt2`.
    pub variant: String,
    /// `α` of the switch, cm² (HDCPT2 only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f64>,
    /// `β` of the switch, cm⁻² (HDCPT2 only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beta: Option<f64>,
    /// `x_ij` with every resonance-prone term replaced, row by row.
    pub anharmonic_constants: Vec<Vec<f64>>,
    /// Fundamentals, cm⁻¹. Smooth but not the method to read single bands
    /// from (it can miss anharmonic shifts by about 50 cm⁻¹).
    pub fundamentals: Vec<f64>,
    /// Second-order zero-point energy, cm⁻¹ (VPT2's: it has no resonant
    /// denominator).
    pub zero_point_energy: f64,
    /// Every replaced term with a non-zero force constant.
    pub replaced: Vec<ReplacedTermInfo>,
}

/// One selected-VCI state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SelectedVciStateInfo {
    /// Variational energy, cm⁻¹, zero-point energy included.
    pub energy: f64,
    /// Variational energy above the lowest state, cm⁻¹.
    pub excitation: f64,
    /// Epstein–Nesbet second-order correction, cm⁻¹: this state's error
    /// estimate (what the selection left out), not a bound.
    pub pt2: f64,
    /// `(E + ΔE)` above the lowest state's, cm⁻¹.
    pub corrected_excitation: f64,
    /// The largest configurations, by descending weight.
    pub contributions: Vec<VciContribution>,
    /// The parity block, a bit per conserved parity.
    pub block: u64,
    /// Integrated absorption from the lowest state, km/mol, when the job
    /// computed dipoles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intensity: Option<f64>,
}

/// Heat-bath selected VCI (`anharmonic.selected_vci`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SelectedVciInfo {
    /// `ε₁`, cm⁻¹.
    pub selection_threshold: f64,
    /// `ε₂`, cm⁻¹.
    pub pt2_threshold: f64,
    /// Total size of the variational spaces.
    pub configurations: usize,
    /// Parity blocks diagonalised.
    pub blocks: usize,
    /// Independent conserved parities found.
    pub parities: usize,
    /// Select–diagonalise cycles run, over every block.
    pub iterations: usize,
    /// Whether every block stopped because selection added nothing.
    pub converged: bool,
    /// Monomials dropped as symmetry-forbidden noise.
    pub screened_terms: usize,
    /// Largest magnitude among them, cm⁻¹.
    pub largest_screened: f64,
    /// The lowest states, ascending.
    pub states: Vec<SelectedVciStateInfo>,
}

/// One band of the resonance ensemble.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EnsembleBandInfo {
    /// Quanta of the band's label.
    pub quanta: Vec<usize>,
    /// The reported value, cm⁻¹.
    pub value: f64,
    /// The reported intensity, km/mol, when the job computed dipoles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intensity: Option<f64>,
    /// The reference GVPT2 value, cm⁻¹.
    pub reference: f64,
    /// Smallest and largest member values, cm⁻¹.
    pub range: [f64; 2],
    /// Their difference, cm⁻¹: a model-form sensitivity, not a confidence
    /// interval.
    pub spread: f64,
    /// Smallest and largest member intensities, km/mol.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intensity_range: Option<[f64; 2]>,
    /// Weight of the label's state in the reference polyad eigenvector.
    pub mixing: f64,
    /// `perturbative` or `escalated`.
    pub treatment: String,
    /// Why it escalated: `frequency-spread`, `intensity-spread`, `mixing`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<String>,
    /// An escalated band's selection error, cm⁻¹.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual_error: Option<f64>,
    /// The local modes of the escalation.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub local_modes: Vec<usize>,
    /// The local VCI excitation before the GVPT2 correction, cm⁻¹.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_vci: Option<f64>,
    /// Weight of the band's configuration in the local VCI state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_weight: Option<f64>,
}

/// The resonance-threshold ensemble (`anharmonic.ensemble`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EnsembleInfo {
    /// Members run.
    pub members: usize,
    /// Labels of the members a setting made ill-posed, left out.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failed_members: Vec<String>,
    /// One record per band, fundamentals first.
    pub bands: Vec<EnsembleBandInfo>,
}

/// A hybrid-level force field (`anharmonic.hybrid`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct HybridInfo {
    /// The lower level's method.
    pub method: String,
    /// The lower level's functional; empty for Hartree–Fock.
    pub functional: String,
    /// The lower level's basis set.
    pub basis: String,
    /// The lower level's harmonic wavenumbers, cm⁻¹.
    pub low_harmonic: Vec<f64>,
    /// Gradients the lower level's force field cost.
    pub low_gradient_evaluations: usize,
    /// For each mode of the job's level, the matched lower-level mode.
    pub mapping: Vec<usize>,
    /// The sign of `J` on each match.
    pub signs: Vec<f64>,
    /// The matched `J²` of each mode.
    pub overlaps: Vec<f64>,
    /// `ω_high − ω_low` per mode, cm⁻¹.
    pub frequency_shifts: Vec<f64>,
    /// The Duschinsky orthogonality defect of the pair of levels.
    pub orthogonality_defect: f64,
    /// Whether the lower level's mass-weighted derivatives were kept.
    pub rescale: bool,
    /// Matched pairs below the warning overlap, in words.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// One mode's coupling strength to the primary modes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ModeStrengthInfo {
    /// The mode.
    pub mode: usize,
    /// `max_p |φ_ppτ|/ω_τ`.
    pub strength: f64,
}

/// A mode-partitioned force field (`anharmonic.partition`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PartitionInfo {
    /// Primary modes.
    pub primary: Vec<usize>,
    /// Auxiliary modes (given, or chosen by the threshold).
    pub auxiliary: Vec<usize>,
    /// Spectator modes, kept harmonic.
    pub spectators: Vec<usize>,
    /// The automatic threshold, when auxiliaries were chosen by it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auxiliary_threshold: Option<f64>,
    /// Coupling strength of every non-primary mode, strongest first.
    pub strengths: Vec<ModeStrengthInfo>,
    /// Gradients evaluated, the reference included.
    pub evaluations: usize,
    /// Gradients the full quartic force field would have cost.
    pub full_evaluations: usize,
    /// Cubic constants left undetermined (zero downstream).
    pub undetermined_cubic: usize,
    /// Quartic constants left undetermined (zero downstream).
    pub undetermined_quartic: usize,
    /// Fundamentals, cm⁻¹: the resonance-treated level for primary and
    /// auxiliary modes, the harmonic wavenumber for spectators.
    pub fundamentals: Vec<f64>,
}
