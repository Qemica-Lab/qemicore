//! Compact correlated active-space diagnostics, not physical error certificates.

use serde::{Deserialize, Serialize};

use crate::{QError, Result};

/// Versioned fixed-orbital correction and report convention.
pub const METHOD: &str = "native-fixed-orbital-sc-nevpt2/2";
/// Scope carried with every report, including when serialized separately.
pub const MODEL: &str = "Native fixed-orbital CASCI-based strongly contracted correction in the actual selected full-space orbital frame, including reference-inactive excitations. Supplied factors retain their provider approximation. The absolute signed correction is a heuristic diagnostic, not a rigorous/calibrated truncation bound, provider-error bound, total-spin/root certificate or physical-accuracy guarantee. Diagnostic energies do not replace the classical SCF result; scalar offsets enter once and nuclei are not automatically added.";

/// Representation actually passed to the native correction, not a source engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ActiveCorrectionInput {
    /// Full real chemists' integrals in the actual selected orbital frame.
    Dense,
    /// Actual ordered orbital-pair factors, reconstructed without refitting.
    OrbitalPairFactors {
        /// Number of supplied factors; zero is a valid zero-interaction input.
        count: usize,
    },
}

/// Summary of a native correction, independent of the legacy outside-MP2 proxy.
///
/// Orbital indices name the input selected frame, not the returned nonactive
/// semicanonical columns. No per-group orbital labels or wavefunction arrays are
/// serialized here. These fields are declarations, not authenticated provenance.
/// Unknown result fields remain readable under the additive schema policy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ActiveCorrectionInfo {
    /// Exact versioned convention [`METHOD`].
    pub method: String,
    /// Explicit scope and omissions [`MODEL`].
    pub model: String,
    /// Actual input representation, without a source-exact replacement claim.
    pub input: ActiveCorrectionInput,
    /// Number of full spatial orbitals, including core and external slots.
    pub full_orbitals: usize,
    /// Ascending reference-inactive input slots; not excluded frozen cores.
    pub core: Vec<usize>,
    /// Ascending selected active input slots, disjoint from `core`.
    pub active: Vec<usize>,
    /// Active alpha electrons, excluding inactive pairs.
    pub alpha_electrons: usize,
    /// Active beta electrons, excluding inactive pairs.
    pub beta_electrons: usize,
    /// CAS reference energy, including the supplied scalar exactly once.
    pub reference_energy_ha: f64,
    /// Signed second-order correction, strictly negative for nonempty groups.
    pub correction_energy_ha: f64,
    /// Reference plus correction, not the classical SCF energy.
    pub total_energy_ha: f64,
    /// Measured projected eigen-residual, not an uncertainty or physical bound.
    pub reference_residual_norm_ha: f64,
    /// Number of strongly contracted perturbers with a nonzero norm.
    pub perturber_count: usize,
    /// Smallest positive contracted gap over the perturbers whose squared
    /// norm exceeds 1e-20 of the total; absent exactly when nothing couples.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimum_gap_ha: Option<f64>,
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "active_correction".into(),
        message: message.into(),
    }
}

impl ActiveCorrectionInfo {
    /// Check current wire conventions and internally consistent summary fields.
    ///
    /// This is not evidence that a calculation ran or that a cached report is
    /// bound to the current request. Consumers must separately validate actual
    /// provider/partition identity and the native solver's support limits.
    ///
    /// # Errors
    /// Refuses obsolete conventions, invalid partitions/counts, nonfinite or
    /// inconsistent energies, and impossible empty/nonempty group summaries.
    pub fn validate(&self) -> Result<()> {
        if self.method != METHOD || self.model != MODEL {
            return Err(invalid("unsupported correction report convention"));
        }
        // The diagnostic takes at most 32 spatial orbitals in its full frame.
        if self.full_orbitals > u64::BITS as usize / 2
            || self.alpha_electrons > self.active.len()
            || self.beta_electrons > self.active.len()
            || [&self.core, &self.active].iter().any(|indices| {
                indices.iter().any(|&p| p >= self.full_orbitals)
                    || indices.windows(2).any(|pair| pair[0] >= pair[1])
            })
            || self.core.iter().any(|p| self.active.contains(p))
        {
            return Err(invalid(
                "invalid full-space partition or active particle counts",
            ));
        }
        if ![
            self.reference_energy_ha,
            self.correction_energy_ha,
            self.total_energy_ha,
            self.reference_residual_norm_ha,
        ]
        .iter()
        .all(|x| x.is_finite())
            || self.reference_residual_norm_ha < 0.0
            || self.correction_energy_ha > 0.0
            || (self.reference_energy_ha + self.correction_energy_ha).to_bits()
                != self.total_energy_ha.to_bits()
        {
            return Err(invalid(
                "nonfinite or inconsistent correction energy summary",
            ));
        }
        let electrons = 2 * self.core.len() + self.alpha_electrons + self.beta_electrons;
        let outside = u32::try_from(self.full_orbitals - self.active.len())
            .map_err(|_| invalid("nonactive orbital count overflow"))?;
        let groups =
            u64::try_from(self.perturber_count).map_err(|_| invalid("perturber count overflow"))?;
        if groups > 3_u64.pow(outside) - 1
            || (groups > 0 && (electrons == 0 || electrons == 2 * self.full_orbitals))
        {
            return Err(invalid("impossible number of nonactive occupation groups"));
        }
        match (self.perturber_count, self.minimum_gap_ha) {
            (0, None) if self.correction_energy_ha == 0.0 => Ok(()),
            (1.., Some(gap)) if gap.is_finite() && gap > 0.0 && self.correction_energy_ha < 0.0 => {
                Ok(())
            }
            _ => Err(invalid(
                "inconsistent nonzero-group count, gap or correction",
            )),
        }
    }
}
