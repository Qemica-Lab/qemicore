//! Explicitly correlated MP2 (`method.method = "MP2-F12"`, **research
//! track**): the request block `method.f12` and the result block
//! `CalcResult::correlation.f12`.
//!
//! Plain strings and numbers only, like the rest of the job schema: this
//! crate sits below `qemicore_corr::mp2_f12` and cannot name its types. The
//! job layer maps the block onto `Mp2F12Settings` and copies the result back
//! field by field, the method's own error budget included.
//!
//! Both blocks are additive: absent, key and all, from every document that
//! does not name the method, so no other run id or result moves.

use serde::{Deserialize, Serialize};

use super::error_term::Budget;

/// Controls of `method.method = "MP2-F12"`. Every member is optional; the
/// resolved values are written back.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct F12Spec {
    /// Exponent `γ` of the Slater-type geminal `−e^{−γr₁₂}/γ`, inverse Bohr.
    /// `1.0` when absent (not basis-tuned).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gamma: Option<f64>,
    /// The auxiliary basis joined to the orbital basis to span the RI space:
    /// the RI correlation-fitting set matched to `method.basis`
    /// (`cc-pVDZ` → `cc-pVDZ-RIFIT`) when absent. No OptRI/CABS set is
    /// vendored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ri_basis: Option<String>,
    /// Eigenvalue of the projected auxiliary overlap below which a CABS
    /// direction is dropped. `1e-8` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cabs_threshold: Option<f64>,
}

/// The complementary auxiliary basis an MP2-F12 run built.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct CabsInfo {
    /// The auxiliary basis joined to the orbital basis.
    pub auxiliary: String,
    /// Orbital-basis functions.
    pub obs_functions: usize,
    /// Functions of the RI space (orbital plus auxiliary).
    pub ri_functions: usize,
    /// CABS orbitals retained.
    pub retained: usize,
    /// Smallest retained eigenvalue of the projected auxiliary overlap.
    pub smallest_retained: f64,
    /// The threshold that was applied.
    pub threshold: f64,
}

/// What an MP2-F12 job computed, energies in Hartree. **Research track**:
/// validated against PySCF's `mp2f12_slow` on He and H₂ only.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct F12Info {
    /// `"research"`: not a deliverable method.
    pub track: String,
    /// The approximation, stated: fixed (SP) amplitudes, approximation C,
    /// with the coupling to the conventional doubles (`"3C(FIX)"`).
    pub approximation: String,
    /// Conventional MP2 correlation energy in the orbital basis.
    pub mp2: f64,
    /// The explicitly correlated pair correction, `ebc_coupling` included.
    pub f12: f64,
    /// The part of `f12` from the coupling through the virtual–CABS Fock
    /// block; `f12 − ebc_coupling` is approximation 3*C(FIX).
    pub ebc_coupling: f64,
    /// The CABS singles correction (a Hartree–Fock basis-set correction).
    pub cabs_singles: f64,
    /// `mp2 + f12 + cabs_singles`: `energy.correlation`.
    pub correlation: f64,
    /// The reference energy plus `correlation`: `energy.total`.
    pub total: f64,
    /// The geminal exponent used, inverse Bohr.
    pub gamma: f64,
    /// Largest deviation of the STG-6G fit from the Slater geminal.
    pub geminal_deviation: f64,
    /// The complementary auxiliary basis.
    pub cabs: CabsInfo,
    /// The method's own budget: MP2 method error, remaining basis error,
    /// RI/CABS incompleteness and the geminal fit, all heuristic.
    pub budget: Budget,
}
