//! The direct random-phase approximation and σ-functionals
//! (`method.method = "RPA"`): the request block `method.rpa` and the result
//! block `CalcResult::rpa`.
//!
//! Plain strings and numbers only, like the rest of the job schema: this
//! crate sits below `qemicore_corr::rpa` and cannot name its types. The job
//! layer maps the block onto `RpaSettings` and copies the result back field
//! by field.
//!
//! Both blocks are additive: absent, key and all, from every document that
//! does not name the method, so no other run id or result moves.

use serde::{Deserialize, Serialize};

/// Controls of `method.method = "RPA"`. Every member is optional; the
/// resolved values are written back.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RpaSpec {
    /// A σ-functional in place of the direct RPA: the published set, `"P1"`,
    /// `"W1"`, `"S1"` or `"S2"`, for the job's functional (`"S1"` on a PBE0
    /// job is σ(S1)@PBE0), or the full label (`"S1@PBE0"`). A set that was
    /// not published for the job's functional, and a label naming another
    /// functional, are refused. Absent: the direct RPA.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma: Option<String>,
    /// Gauss–Legendre points on the imaginary-frequency axis; `50` when
    /// absent, the rule the σ-functional parametrisations were made on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quadrature: Option<u32>,
    /// `x₀` of the map `ν = x₀(1 + t)/(1 − t)`, Hartree; `2.5` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    /// Lowest orbitals left out of the response; `0` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frozen_core: Option<u32>,
    /// The three-index interaction the response is built from: `"ri"`, a
    /// density fit over a correlation-fitting set, or `"cholesky"`, a
    /// pivoted Cholesky decomposition of the exact integrals. `"ri"` when a
    /// set matched to `method.basis` is vendored, `"cholesky"` otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interaction: Option<String>,
    /// The correlation-fitting set of `interaction = "ri"`; the set matched
    /// to `method.basis` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auxiliary: Option<String>,
    /// The pivot threshold of `interaction = "cholesky"`, Hartree; `1e-10`
    /// when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cholesky_threshold: Option<f64>,
}

/// What an RPA or σ-functional job computed, energies in Hartree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RpaInfo {
    /// `RPA`, or the σ-functional's label (`σ(S1)@PBE0`).
    pub functional: String,
    /// The reference the orbitals and orbital energies are from: `RHF`, or
    /// `RKS/<functional>`.
    pub reference: String,
    /// The Hartree–Fock energy functional on the reference orbitals, nuclear
    /// repulsion included ("EXX").
    pub exchange_energy: f64,
    /// How `exchange_energy` was obtained.
    pub exchange_source: String,
    /// The direct-RPA correlation energy.
    pub rpa_correlation: f64,
    /// What the σ-functional adds to the direct RPA; absent without one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma_correction: Option<f64>,
    /// The correlation energy of the method: `rpa_correlation`, plus
    /// `sigma_correction` when there is one. `energy.correlation`.
    pub correlation: f64,
    /// `exchange_energy + correlation`: `energy.total`.
    pub total: f64,
    /// Points of the frequency rule the energies were computed on.
    pub quadrature: usize,
    /// Points of the rule they were checked on.
    pub check_quadrature: usize,
    /// `x₀` of the frequency map, Hartree.
    pub scale: f64,
    /// The difference of the correlation energy between the two rules: the
    /// numeric term of the budget.
    pub quadrature_spread: f64,
    /// The largest eigenvalue of `−Π` met, when eigenvalues were taken (a
    /// σ-functional).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub largest_eigenvalue: Option<f64>,
    /// Orbitals left out of the response.
    pub frozen_core: usize,
    /// The interaction, as the method names it.
    pub interaction: String,
    /// Vectors of the interaction.
    pub rank: usize,
    /// What the numbers are and are not.
    pub statement: String,
}
