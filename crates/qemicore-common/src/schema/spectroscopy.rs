//! Magnetic-resonance and spin–orbit spectroscopy: the request blocks of
//! `task.prop = "nmr"`, `"hyperfine"`, `"gshift"` and `"soc"`, and the one
//! result block, `CalcResult::spectroscopy`, that carries whichever of them
//! ran.
//!
//! Plain strings and numbers only, like the rest of the job schema: this
//! crate sits below the property code and cannot name its types. The job
//! layer maps these blocks onto `qemicore_props::{nmr, hyperfine, gtensor,
//! soc}` and copies each result back field by field, the property's own
//! error budget included.
//!
//! Every block is additive: absent, key and all, from every document that
//! does not ask for its property, so no other run id or result moves.

use serde::{Deserialize, Serialize};

use super::error_term::Budget;

/// Controls of `task.prop = "nmr"`. Every member is optional; the resolved
/// values are written back.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct NmrSpec {
    /// `"giao"` (London orbitals, the default; `"london"` is written back
    /// as `"giao"`) or `"common"`, with `origin`. A Kohn–Sham reference
    /// takes a common origin only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gauge: Option<String>,
    /// The common gauge origin in Ångström, in the frame of `mol.geom`;
    /// required by `gauge = "common"` and refused by every other gauge.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<[f64; 3]>,
    /// Solve the coupled-perturbed equations (`true`, the default) or drop
    /// the two-electron response.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coupled: Option<bool>,
    /// Zero-based atoms whose shielding is wanted; every atom when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub atoms: Option<Vec<usize>>,
}

/// One nucleus of `task.hyperfine.nuclei`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct NucleusSpec {
    /// Zero-based atom index.
    pub atom: usize,
    /// Mass number of the isotope; the element's default magnetic isotope
    /// when absent (written back).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub isotope: Option<u32>,
}

/// Controls of `task.prop = "hyperfine"`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HyperfineSpec {
    /// The nuclei, in report order; every atom whose element has a magnetic
    /// isotope when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nuclei: Option<Vec<NucleusSpec>>,
}

/// Controls of `task.prop = "gshift"`, the spin–orbit-free part of the EPR
/// `g`-shift.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GShiftSpec {
    /// Gauge of the diamagnetic operator: `"giao"` (the default) or
    /// `"common"`, with `origin`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gauge: Option<String>,
    /// The common gauge origin in Ångström; required by `gauge = "common"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<[f64; 3]>,
    /// The spin–orbit operator of the spin–orbit/orbital-Zeeman term:
    /// `"omitted"` (the default: the partial shift, the term named in the
    /// budget's omissions), or for the full `g`-tensor of a UHF or UKS
    /// reference `"mean_field"` (SOMF), `"one_centre"` (AMFI-style),
    /// `"one_electron"` (bare Breit–Pauli) or `"breit_pauli"` (the
    /// two-electron Breit–Pauli operator).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin_orbit: Option<String>,
    /// Whether the orbital-Zeeman response of the full `g`-tensor is
    /// coupled (`true`, the default, written back) or uncoupled. Read with
    /// a spin–orbit operator only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coupled: Option<bool>,
}

/// Controls of `task.prop = "soc"`: spin–orbit coupling by state
/// interaction between spin-free singlets and triplets.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SocSpec {
    /// The spin-free states: `"tda"` (the default; CIS on Hartree–Fock),
    /// `"cis"` (Hartree–Fock only, written back as `"tda"`) or `"casci"`
    /// (over `task.active_space`, Hartree–Fock orbitals). Full TDDFT is
    /// refused by name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub states: Option<String>,
    /// Singlet excitations of a TDA job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub singlets: Option<u32>,
    /// Triplet excitations of a TDA job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triplets: Option<u32>,
    /// Lowest roots of the `M_S = 0` sector of a CASCI job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roots: Option<u32>,
    /// The effective one-electron operator: `"somf"` (the default),
    /// `"amfi"` (its one-centre form) or `"one_electron"` (bare
    /// Breit–Pauli); or each with its one-electron term picture-changed by
    /// the spin-free X2C-1e decoupling, `"x2c_somf"`, `"x2c_amfi"` and
    /// `"x2c_one_electron"` (the two-electron terms stay Breit–Pauli). The
    /// states stay nonrelativistic: an X2C operator is evaluated between
    /// the same spin-free states, an operator comparison at fixed states.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operator: Option<String>,
    /// Temperature of the thermal phosphorescence average, kelvin.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
}

/// A property's error budget with the unit its terms are in. Never summed
/// with the energy budget `unc`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PropertyBudgetInfo {
    /// `"ppm"`, `"MHz"`, `"ppt"` or `"cm^-1"`.
    pub unit: String,
    /// Terms and named omissions; a budget with an omission has no total.
    pub budget: Budget,
}

/// A 3×3 tensor reduced to the numbers spectroscopists quote.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PrincipalInfo {
    /// `tr T / 3`.
    pub isotropic: f64,
    /// Eigenvalues of the symmetric part, ascending.
    pub values: [f64; 3],
    /// `t₃ − (t₁ + t₂)/2` over the ascending principal values.
    pub anisotropy: f64,
    /// Largest `|T_kl − T_lk|`; the antisymmetric part is reported, not dropped.
    pub antisymmetry: f64,
}

/// What a spectroscopy job computed. Exactly one member is present.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SpectroscopyResult {
    /// The reference the property was evaluated on: `RHF`, `RKS`, `UHF`,
    /// `UKS` or `ROHF`.
    pub reference: String,
    /// NMR shieldings, for `task.prop = "nmr"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nmr: Option<NmrResult>,
    /// Hyperfine tensors, for `task.prop = "hyperfine"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hyperfine: Option<HyperfineResult>,
    /// The spin–orbit-free `g`-shift, for `task.prop = "gshift"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gshift: Option<GShiftResult>,
    /// Spin–orbit couplings, for `task.prop = "soc"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub soc: Option<SocResult>,
}

/// NMR shielding tensors in ppm.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct NmrResult {
    /// `"giao"` or `"common"`.
    pub gauge: String,
    /// The common origin in Bohr, for a common-origin result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin_bohr: Option<[f64; 3]>,
    /// Whether the response was coupled.
    pub coupled: bool,
    /// `"ppm"`.
    pub unit: String,
    /// One entry per requested atom, in request order.
    pub nuclei: Vec<NmrShieldingInfo>,
    /// Conjugate-gradient iterations per field direction (zero uncoupled).
    pub iterations: [usize; 3],
    /// Largest relative residual a response solve finished on.
    pub residual: f64,
    /// The property's own error budget, in ppm.
    pub errors: PropertyBudgetInfo,
}

/// The shielding tensor of one nucleus, field index first.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct NmrShieldingInfo {
    /// Zero-based atom index.
    pub atom: usize,
    /// Element symbol.
    pub element: String,
    /// `σ_kl`, ppm.
    pub tensor_ppm: [[f64; 3]; 3],
    /// Diamagnetic part, ppm.
    pub diamagnetic_ppm: [[f64; 3]; 3],
    /// Paramagnetic part, ppm.
    pub paramagnetic_ppm: [[f64; 3]; 3],
    /// Isotropic shielding, principal values and anisotropy, ppm.
    pub principal_ppm: PrincipalInfo,
}

/// First-order hyperfine coupling tensors in MHz.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct HyperfineResult {
    /// The molecule's spin `S`.
    pub spin: f64,
    /// `"MHz"`.
    pub unit: String,
    /// One entry per requested nucleus, in request order.
    pub nuclei: Vec<HyperfineNucleusInfo>,
    /// The property's own error budget, in MHz.
    pub errors: PropertyBudgetInfo,
}

/// The hyperfine tensor of one nucleus.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct HyperfineNucleusInfo {
    /// Zero-based atom index.
    pub atom: usize,
    /// Element symbol.
    pub element: String,
    /// Mass number of the isotope.
    pub isotope: u32,
    /// Twice its nuclear spin, `2I`.
    pub two_spin: u32,
    /// Its nuclear `g`-factor, signed.
    pub g_factor: f64,
    /// Spin density at the nucleus, `a₀⁻³`.
    pub spin_density_au: f64,
    /// Fermi-contact coupling `A_iso`, MHz.
    pub isotropic_mhz: f64,
    /// Traceless spin-dipolar tensor, MHz.
    pub dipolar_mhz: [[f64; 3]; 3],
    /// `A_iso 1 + A_dip`, MHz.
    pub tensor_mhz: [[f64; 3]; 3],
    /// Principal values of the total tensor, MHz.
    pub principal_mhz: PrincipalInfo,
}

/// The spin–orbit-free terms of the `g`-shift, in ppt. Not a `g`-tensor:
/// the dominant spin–orbit/orbital-Zeeman term is named among the budget's
/// omissions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GShiftResult {
    /// The molecule's spin `S`.
    pub spin: f64,
    /// `"ppt"`.
    pub unit: String,
    /// `Δg_RMC`, isotropic, ppt.
    pub relativistic_mass_ppt: f64,
    /// `Δg_GC(1e)`, field index first, ppt.
    pub gauge_correction_ppt: [[f64; 3]; 3],
    /// `Δg_RMC 1 + Δg_GC(1e)`, ppt: partial by construction.
    pub partial_shift_ppt: [[f64; 3]; 3],
    /// `tr(partial_shift) / 3`, ppt.
    pub partial_isotropic_ppt: f64,
    /// Whether the diamagnetic operator used London orbitals.
    pub london: bool,
    /// The common origin in Bohr, for a common-origin result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin_bohr: Option<[f64; 3]>,
    /// The property's own error budget, in ppt: it names `Δg_SO/OZ` for the
    /// partial shift, and the two-electron gauge correction for the full
    /// tensor.
    pub errors: PropertyBudgetInfo,
    /// The full `g`-tensor, when `task.gshift.spin_orbit` named an operator.
    /// Absent, key and all, from the partial shift.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensor: Option<Box<GTensorInfo>>,
}

/// The full `g`-tensor: `Δg = Δg_RMC 1 + Δg_GC(1e) + Δg_SO/OZ`, in ppt,
/// field index first. The two-electron gauge correction is omitted and
/// named in the budget.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GTensorInfo {
    /// The spin–orbit operator: `mean_field`, `one_centre`, `one_electron`
    /// or `breit_pauli`.
    pub spin_orbit: String,
    /// Whether the orbital-Zeeman response was coupled.
    pub coupled: bool,
    /// The one-electron spin–orbit part of `Δg_SO/OZ`.
    pub spin_orbit_one_electron_ppt: [[f64; 3]; 3],
    /// The two-electron spin–orbit part (zero for `one_electron`).
    pub spin_orbit_two_electron_ppt: [[f64; 3]; 3],
    /// `Δg_SO/OZ`.
    pub spin_orbit_ppt: [[f64; 3]; 3],
    /// `Δg`, the whole shift.
    pub shift_ppt: [[f64; 3]; 3],
    /// `tr Δg / 3`.
    pub isotropic_shift_ppt: f64,
    /// `g = g_e 1 + Δg`, dimensionless.
    pub g: [[f64; 3]; 3],
    /// Principal shifts `√eig(g gᵀ) − g_e`, ascending, ppt.
    pub principal_shift_ppt: [f64; 3],
    /// Conjugate-gradient iterations per spin (alpha first) and field
    /// direction.
    pub iterations: [[usize; 3]; 2],
    /// Largest relative residual a response solve finished on.
    pub residual: f64,
}

/// Spin–orbit coupling by state interaction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SocResult {
    /// `"tda"` (CIS on Hartree–Fock) or `"casci"`.
    pub states: String,
    /// `"somf"`, `"amfi"`, `"one_electron"` or their `"x2c_"` forms.
    pub operator: String,
    /// For an X2C operator, the measured relative change of its one-electron
    /// term, `max |Z^X2C(1e) − Z^BP(1e)| / max |Z^BP(1e)|`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub picture_change: Option<f64>,
    /// The CASCI active space as `[electrons, orbitals]`, for a CASCI job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_space: Option<[u32; 2]>,
    /// The convention every element follows.
    pub convention: String,
    /// The spin-free levels, energies above the lowest.
    pub levels: Vec<SocLevelInfo>,
    /// Couplings between pairs of levels (singlet pairs vanish and are
    /// omitted).
    pub pairs: Vec<SocPairInfo>,
    /// Eigenstates of `E + H_SO`, ascending.
    pub mixed: Vec<SocMixedInfo>,
    /// Radiative decay of the lowest triplet, when there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phosphorescence: Option<PhosphorescenceInfo>,
    /// Measured relative `max |H_ab − conj(H_ba)|` before averaging.
    pub hermiticity_error: f64,
    /// What the state interaction leaves out, as named omissions.
    pub errors: PropertyBudgetInfo,
}

/// One spin-free state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SocLevelInfo {
    /// `S0`, `S1`, …, `T1`, … per multiplicity, in energy order.
    pub label: String,
    /// `2S + 1`.
    pub multiplicity: usize,
    /// Energy above the lowest spin-free state, Hartree.
    pub energy_hartree: f64,
    /// The same in electronvolts.
    pub energy_ev: f64,
}

/// One element `⟨S M|H_SO|S′ M′⟩`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SocElementInfo {
    /// `2M` of the bra.
    pub bra_twice_m: i64,
    /// `2M′` of the ket.
    pub ket_twice_m: i64,
    /// Real part, cm⁻¹.
    pub re_cm: f64,
    /// Imaginary part, cm⁻¹.
    pub im_cm: f64,
}

/// Every element between two spin-free levels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SocPairInfo {
    /// Bra level label.
    pub bra: String,
    /// Ket level label.
    pub ket: String,
    /// `√(Σ |⟨S M|H_SO|S′ M′⟩|²)`, cm⁻¹: the phase-free figure usually quoted.
    pub root_sum_square_cm: f64,
    /// Largest deviation of an element from its Wigner–Eckart value, cm⁻¹.
    pub wigner_eckart_residual_cm: f64,
    /// All `(2S+1)(2S′+1)` elements.
    pub elements: Vec<SocElementInfo>,
}

/// One spin–orbit-coupled state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SocMixedInfo {
    /// Energy on the scale of the levels, Hartree.
    pub energy_hartree: f64,
    /// The level with the largest weight.
    pub dominant: String,
    /// Weight of each level, in level order.
    pub weights: Vec<f64>,
    /// Oscillator strength to the mixed ground state.
    pub oscillator_strength: f64,
    /// Einstein `A` to the mixed ground state, s⁻¹.
    pub emission_rate_per_s: f64,
}

/// One sublevel of the lowest triplet.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SocSublevelInfo {
    /// Index into `mixed`.
    pub mixed: usize,
    /// Its weight on the triplet.
    pub weight: f64,
    /// Energy above the lowest of the three, cm⁻¹.
    pub splitting_cm: f64,
    /// Einstein `A` to the mixed ground state, s⁻¹.
    pub rate_per_s: f64,
}

/// Radiative decay of the lowest triplet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PhosphorescenceInfo {
    /// The triplet's label.
    pub triplet: String,
    /// Its three sublevels, ascending in energy.
    pub sublevels: Vec<SocSublevelInfo>,
    /// Temperature of the Boltzmann average, kelvin.
    pub temperature_k: f64,
    /// Boltzmann-averaged rate, s⁻¹.
    pub thermal_rate_per_s: f64,
    /// `1 / thermal_rate`, s; absent for a zero rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radiative_lifetime_s: Option<f64>,
}
