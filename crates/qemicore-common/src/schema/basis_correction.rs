//! The density-based basis-set correction of a correlated energy
//! (`method.basis_correction`): the request block and the result block
//! `CalcResult::basis_correction`.
//!
//! Plain strings and numbers only: this crate sits below
//! `qemicore_corr::dbbsc`. Both blocks are additive: absent, key and all,
//! from every document that does not ask for the correction, so no other
//! run id or result moves.

use serde::{Deserialize, Serialize};

use super::f12::CabsInfo;
use super::job::GridSpec;
use super::result::QuadratureGrid;

/// Controls of the basis-set correction added to a closed-shell MP2, CCSD
/// or CCSD(T) energy. Every member is optional; the resolved values are
/// written back.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BasisCorrectionSpec {
    /// The correction: `"dbbsc"`, the density-based basis-set correction,
    /// and nothing else. `"dbbsc"` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// The on-top pair density of the functional: `"ueg"` (PBE-UEG, the
    /// default) or `"extrapolated"` (PBE-OT).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on_top: Option<String>,
    /// Whether the CABS singles correction of the Hartree–Fock energy is
    /// added. Absent: added when an auxiliary basis is named or one matched
    /// to `method.basis` is vendored, left out (and said so) otherwise.
    /// `true` without an auxiliary basis is refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cabs_singles: Option<bool>,
    /// The auxiliary basis joined to the orbital basis for the CABS singles:
    /// the RI correlation-fitting set matched to `method.basis` when absent,
    /// as for MP2-F12.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ri_basis: Option<String>,
    /// Eigenvalue of the projected auxiliary overlap below which a CABS
    /// direction is dropped; `1e-8` when absent. Read with the CABS singles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cabs_threshold: Option<f64>,
    /// The quadrature of the density correction; the `"fine"` preset when
    /// absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid: Option<GridSpec>,
}

/// What the basis-set correction of a job was, energies in Hartree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BasisCorrectionInfo {
    /// `"dbbsc"`.
    pub kind: String,
    /// The correlated method the correction was added to.
    pub method: String,
    /// The functional: `PBE-UEG` or `PBE-OT`.
    pub on_top: String,
    /// The density-functional correction of the correlation energy. Never
    /// positive.
    pub density_correction: f64,
    /// The CABS singles correction of the Hartree–Fock energy; absent when
    /// it was not computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cabs_singles: Option<f64>,
    /// The complementary auxiliary basis of the CABS singles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cabs: Option<CabsInfo>,
    /// Why there are no CABS singles, when there are none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cabs_singles_omitted: Option<String>,
    /// `density_correction + cabs_singles`: what was added to the method's
    /// total energy.
    pub total: f64,
    /// The method's total energy before the correction.
    pub uncorrected_total: f64,
    /// `uncorrected_total + total`: `energy.total`.
    pub corrected_total: f64,
    /// Mean range-separation parameter `μ` of the basis over the points
    /// that carry a correction, weighted by the opposite-spin pair density,
    /// inverse Bohr. Grows as the basis is completed.
    pub mean_mu: f64,
    /// Orbitals per spin left out, as the correlated method left them out.
    pub frozen_core: usize,
    /// The quadrature of the density correction.
    pub grid: QuadratureGrid,
    /// The correlated density integrated on that grid: the correlated
    /// electron count, to quadrature accuracy.
    pub grid_electrons: f64,
    /// Points where the effective interaction was not positive and no
    /// correction was made.
    pub uncorrected_points: usize,
    /// What the correction is and is not.
    pub statement: String,
}
