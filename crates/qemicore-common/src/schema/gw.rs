//! One-shot G₀W₀ quasiparticle energies and the static-screening
//! Bethe–Salpeter equation (**research track**): the request blocks
//! `task.gw` (molecules) and `cell.gw` (plane-wave crystals), and the result
//! blocks `CalcResult::gw` and `PlaneWaveResult::gw`.
//!
//! Plain strings and numbers only: this crate sits below `qemicore_corr::gw`,
//! `qemicore_corr::bse` and `qemicore_wannier::gw` and cannot name their
//! types. The job layer maps the blocks onto their settings and copies each
//! result back field by field, every quasiparticle's budget included.
//!
//! Every block is additive: absent, key and all, from every document that
//! does not ask for `task.prop = "gw"`, so no other run id or result moves.

use serde::{Deserialize, Serialize};

use super::error_term::Budget;

/// Controls of a molecular `task.prop = "gw"`. Every member is optional;
/// the resolved values are written back.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GwSpec {
    /// `"ac"` (imaginary axis and Padé continuation, the default) or
    /// `"exact"` (the fully analytic self-energy from the RPA
    /// eigenproblem; tiny molecules only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency: Option<String>,
    /// `"frontier"` (HOMO and LUMO, the default), `"all"` (every orbital
    /// above the frozen core) or `"selected"`, with `selected`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orbitals: Option<String>,
    /// Zero-based MO indices, read by `orbitals = "selected"` only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected: Option<Vec<usize>>,
    /// `"iterative"` (Newton's method, the default) or `"linearised"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solution: Option<String>,
    /// Lowest orbitals excluded from the polarisability and the
    /// correlation self-energy. `0` (all-electron) when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frozen_core: Option<usize>,
    /// The three-index factorisation of the Coulomb interaction:
    /// `"ri"` (density fitting over `auxiliary`) or `"cholesky"` (pivoted
    /// Cholesky of the exact integrals at `cholesky_threshold`). `"ri"`
    /// when a fitting set matched to the basis is vendored, otherwise
    /// `"cholesky"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interaction: Option<String>,
    /// The fitting set of `interaction = "ri"`; the RIFIT set matched to
    /// `method.basis` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auxiliary: Option<String>,
    /// The pivot threshold of `interaction = "cholesky"`, Hartree. `1e-10`
    /// when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cholesky_threshold: Option<f64>,
    /// Neutral excitations by the Bethe–Salpeter equation on the
    /// quasiparticle energies; none when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bse: Option<BseSpec>,
}

/// Controls of the Bethe–Salpeter excitations of a molecular G₀W₀ job.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BseSpec {
    /// The Tamm–Dancoff approximation (`B = 0`). `false` (the full BSE)
    /// when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tda: Option<bool>,
    /// Lowest excitations reported. `5` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nstates: Option<usize>,
    /// `"singlet"` (the default) or `"triplet"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin: Option<Spin>,
}

/// Spin symmetry of the BSE excitations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum Spin {
    /// The bare exchange term is in the kernel.
    Singlet,
    /// It is not.
    Triplet,
}

/// One orbital's G₀W₀ quasiparticle energy and its parts, Hartree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct QuasiparticleInfo {
    /// Zero-based MO index.
    pub orbital: usize,
    /// Mean-field orbital energy `ε`.
    pub mean_field: f64,
    /// `⟨n|Σ^x|n⟩`.
    pub exchange: f64,
    /// `⟨n|v^mf|n⟩` of the reference.
    pub potential: f64,
    /// `Re Σ^c` where the equation was solved.
    pub correlation: f64,
    /// The quasiparticle energy `E`.
    pub energy: f64,
    /// `Z = 1/(1 − Re Σ^c')`.
    pub renormalisation: f64,
    /// Newton steps (one when linearised).
    pub iterations: u32,
    /// The error budget of `energy`, heuristic.
    pub budget: Budget,
}

/// One Bethe–Salpeter excitation, Hartree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BseExcitationInfo {
    /// Excitation energy `Ω`.
    pub energy: f64,
    /// Occupied orbital of the dominant pair.
    pub hole: usize,
    /// Virtual orbital of the dominant pair.
    pub particle: usize,
    /// `|X_ia|²` of the dominant pair.
    pub weight: f64,
    /// The error budget of `energy`, heuristic; the quasiparticle energies'
    /// own error is not carried.
    pub budget: Budget,
}

/// What the Bethe–Salpeter equation produced.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BseInfo {
    /// `"singlet"` or `"triplet"`.
    pub spin: String,
    /// Whether `B` was dropped.
    pub tda: bool,
    /// Occupied–virtual pairs of the problem.
    pub dimension: usize,
    /// `E_LUMO − E_HOMO` of the quasiparticle energies on the diagonal.
    pub quasiparticle_gap: f64,
    /// How the diagonal was built: computed levels at their quasiparticle
    /// energies, every other level shifted rigidly (a scissor).
    pub diagonal: String,
    /// The lowest excitations, ascending.
    pub excitations: Vec<BseExcitationInfo>,
}

/// What a molecular G₀W₀ job computed (`CalcResult::gw`). **Research
/// track.** Energies in Hartree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GwResult {
    /// `"research"`: not a deliverable method.
    pub track: String,
    /// The mean-field start: `"RHF"` or `"RKS/<functional>"`.
    pub reference: String,
    /// `"ac"` or `"exact"`.
    pub frequency: String,
    /// `"iterative"` or `"linearised"`.
    pub solution: String,
    /// The interaction's origin, as the method states it.
    pub interaction: String,
    /// Vectors of the factorised interaction.
    pub rank: usize,
    /// Orbitals excluded from the correlation.
    pub frozen_core: usize,
    /// One per computed orbital, ascending.
    pub quasiparticles: Vec<QuasiparticleInfo>,
    /// `−E_HOMO`, when the HOMO was computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ionisation_potential: Option<f64>,
    /// `−E_LUMO`, when the LUMO was computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub electron_affinity: Option<f64>,
    /// The lowest direct-RPA excitation of the reference (`"exact"` only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lowest_excitation: Option<f64>,
    /// The Bethe–Salpeter excitations, when `task.gw.bse` asked for them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bse: Option<BseInfo>,
    /// What no budget here estimates.
    pub omitted: Vec<String>,
}

/// Controls of a plane-wave `task.prop = "gw"`. `bands` and `cutoff_ha`
/// have no default; every other member is resolved and written back.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CellGwSpec {
    /// Divisions of the full Γ-centred mesh of states and momentum
    /// transfers. Default: `cell.plane_wave.kmesh.divisions`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh: Option<[u32; 3]>,
    /// Bands in the polarisation and the self-energy sum, occupied and
    /// empty.
    pub bands: u32,
    /// Dielectric cutoff on `|q+G|²/2`, Hartree; at most the wavefunction
    /// cutoff.
    pub cutoff_ha: f64,
    /// Mesh points (indices into the full mesh) whose band edges are
    /// computed. `[0]` (Γ) when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kpoints: Option<Vec<usize>>,
    /// `"linearised"` (the default) or `"iterative"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solution: Option<String>,
    /// The `q → 0` treatment of the bare exchange: `"madelung"` (the
    /// default, consistent with the head of the correlation) or
    /// `"spencer_alavi"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub singularity: Option<String>,
    /// The static-screening Bethe–Salpeter equation on the job's own Bloch
    /// states and quasiparticle levels (`qemicore_wannier::bse`), when
    /// present: the optical (`q = 0`) excitons, their binding and the
    /// absorption onset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bse: Option<CellBseSpec>,
}

/// Controls of a plane-wave job's Bethe–Salpeter excitons (`cell.gw.bse`).
/// Every member is optional; the resolved values are written back.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CellBseSpec {
    /// The Tamm–Dancoff approximation (`B = 0`); `true` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tda: Option<bool>,
    /// Lowest excitons reported; `5` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nstates: Option<usize>,
    /// Lorentzian half-width of `ε₂(ω)`, Hartree; `0.005` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub broadening: Option<f64>,
    /// `"singlet"` (the default; optically active), `"triplet"` (dark, no
    /// spectrum), `"exchange_only"` or `"independent"` (validation limits).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel: Option<String>,
    /// Highest occupied bands in the transition space; every occupied band
    /// when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valence: Option<usize>,
    /// Lowest empty bands in the transition space; every empty band of
    /// `cell.gw.bands` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conduction: Option<usize>,
}

/// One exciton of a plane-wave BSE, Hartree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveExciton {
    /// Excitation energy `Ω`.
    pub energy: f64,
    /// Mesh point of the dominant transition.
    pub kpoint: usize,
    /// Valence band of the dominant transition.
    pub valence: usize,
    /// Conduction band of the dominant transition.
    pub conduction: usize,
    /// `|X_t|²` of the dominant transition.
    pub weight: f64,
    /// Squared transition dipole along x, y and z, bohr² (zero for
    /// triplets).
    pub dipole: [f64; 3],
    /// The budget of `energy`; partial (no total).
    pub budget: Budget,
}

/// The absorption of a plane-wave BSE, summarised.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveAbsorption {
    /// Lorentzian half-width `η`, Hartree.
    pub broadening: f64,
    /// Frequency grid: first, last, points (Hartree).
    pub grid: [f64; 3],
    /// Fraction of its maximum at which an onset is read.
    pub onset_fraction: f64,
    /// Lowest frequency where the direction-averaged `ε₂` with the kernel
    /// reaches that fraction of its maximum.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub onset: Option<f64>,
    /// The same of the independent-quasiparticle `ε₂`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub independent_onset: Option<f64>,
    /// Frequency of the direction-averaged `ε₂` maximum with the kernel.
    pub peak: f64,
    /// That maximum.
    pub peak_epsilon2: f64,
    /// `ε₁(0)` with the kernel along x, y and z.
    pub static_epsilon1: [f64; 3],
    /// `ε₁(0)` of the independent transitions.
    pub static_independent: [f64; 3],
}

/// What a plane-wave BSE computed (`PlaneWaveGw::bse`). **Research track.**
/// Energies in Hartree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveBse {
    /// `"singlet"`, `"triplet"`, `"exchange_only"` or `"independent"`.
    pub kernel: String,
    /// Whether `B` was dropped.
    pub tda: bool,
    /// Transitions.
    pub dimension: usize,
    /// The bands of the transition window, `[first, end)`.
    pub window: [usize; 2],
    /// Where the levels came from: `"quasiparticles"`, or
    /// `"quasiparticle_shift"` (the mean G₀W₀ corrections of the computed
    /// edges applied to every valence and conduction level of the window).
    pub levels: String,
    /// The valence and conduction shifts of a `quasiparticle_shift`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shifts: Option<[f64; 2]>,
    /// The lowest transition energy of the window, quasiparticle levels.
    pub quasiparticle_gap: f64,
    /// The same of the Kohn–Sham levels.
    pub kohn_sham_gap: f64,
    /// `quasiparticle_gap − Ω₁`: the binding of the lowest exciton.
    pub binding_energy: f64,
    /// `ξ_ε`, the `q = 0` term of the direct kernel, when it enters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screened_madelung: Option<f64>,
    /// Plane waves of the largest kernel sphere.
    pub kernel_plane_waves: usize,
    /// Relative departure of `A` from Hermiticity before symmetrisation.
    pub hermiticity: f64,
    /// Lowest eigenvalue of the problem's matrix (positive: stable).
    pub stability: f64,
    /// Largest eigenpair residual.
    pub largest_residual: f64,
    /// The lowest excitons, ascending.
    pub excitons: Vec<PlaneWaveExciton>,
    /// The absorption, for a bright kernel.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub absorption: Option<PlaneWaveAbsorption>,
    /// Conditions the caller should know about, verbatim.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// What no budget here estimates, verbatim.
    pub omitted: Vec<String>,
}

/// One state's periodic G₀W₀ quasiparticle energy, Hartree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveQuasiparticle {
    /// Index into the full mesh.
    pub kpoint: usize,
    /// Its reciprocal fractional coordinates.
    pub fractional: [f64; 3],
    /// Band.
    pub band: usize,
    /// Kohn–Sham level `ε`.
    pub mean_field: f64,
    /// `Σ^x` with the chosen kernel.
    pub exchange: f64,
    /// `Σ^x` with the Spencer–Alavi kernel.
    pub exchange_truncated: f64,
    /// `Σ^x` with the Madelung term.
    pub exchange_madelung: f64,
    /// `⟨v_xc⟩`.
    pub potential: f64,
    /// `Re Σ^c` where the equation was solved.
    pub correlation: f64,
    /// `Z`.
    pub renormalisation: f64,
    /// The quasiparticle energy `E`.
    pub energy: f64,
    /// Change of `E` when the Padé approximant is refitted with two fewer
    /// points.
    pub continuation_spread: f64,
    /// The budget of `energy`; partial (no total).
    pub budget: Budget,
}

/// What a plane-wave G₀W₀ job computed (`PlaneWaveResult::gw`). **Research
/// track.** Energies in Hartree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlaneWaveGw {
    /// `"research"`: not a deliverable method.
    pub track: String,
    /// Divisions of the full mesh.
    pub mesh: [usize; 3],
    /// Bands in the polarisation and the sum.
    pub bands: usize,
    /// Dielectric cutoff, Hartree.
    pub cutoff_ha: f64,
    /// `"linearised"` or `"iterative"`.
    pub solution: String,
    /// `"madelung"` or `"spencer_alavi"`.
    pub singularity: String,
    /// Doubly occupied bands.
    pub occupied: usize,
    /// The Fermi level of the continuation, midgap.
    pub fermi_level: f64,
    /// Lowest empty minus highest occupied Kohn–Sham level over the mesh.
    pub kohn_sham_gap: f64,
    /// Lowest empty minus highest occupied quasiparticle energy among the
    /// computed states, when both sides were computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gap: Option<f64>,
    /// The static macroscopic RPA tensor of this mesh, with local fields.
    pub epsilon: [[f64; 3]; 3],
    /// The same without local fields.
    pub epsilon_without_local_fields: [[f64; 3]; 3],
    /// `ξ` of the Born–von Kármán supercell.
    pub madelung: f64,
    /// Plane waves of the largest dielectric matrix.
    pub plane_waves: usize,
    /// Largest eigenpair residual of the states.
    pub largest_residual: f64,
    /// One per state, by mesh point then band.
    pub quasiparticles: Vec<PlaneWaveQuasiparticle>,
    /// Conditions the caller should know about, verbatim.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// What no budget here estimates, verbatim.
    pub omitted: Vec<String>,
    /// The Bethe–Salpeter excitons on the same states, when `cell.gw.bse`
    /// asked for them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bse: Option<PlaneWaveBse>,
}
