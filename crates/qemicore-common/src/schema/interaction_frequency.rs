//! Additive retained complete-energy frequency provenance, not cache authenticity.
use super::{interaction_nuclear::Geometry, result::Energies};
use serde::{Deserialize, Serialize};

/// One ordered outer displacement with its complete native gradient binding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "InteractionFrequencyEvaluation")
)]
pub struct Evaluation {
    /// Actual geometry in input order, Bohr.
    pub geometry: Geometry,
    /// Full native energy, including requested correlation.
    pub energy: Energies,
    /// Cartesian complete-energy gradient, Hartree/Bohr.
    pub gradient: Vec<[f64; 3]>,
    /// Full native primary-payload binding at this displacement.
    pub primary_hash: String,
    /// Binding of all ordered inner complete-energy evaluations.
    pub stencil_hash: String,
    /// Native reference convention.
    pub reference: String,
    /// Native density/overlap binding.
    pub density_hash: String,
    /// Internal displacement binding.
    pub native_hash: String,
}

/// Exact generated Hessian, primary and output bindings for native frequencies.
/// Actual masses/modes live in `freq.normal_modes`; thermal controls and results
/// live in `thermo`. All are covered by the report binding, not authenticated by it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "InteractionFrequencyJournal")
)]
pub struct Journal {
    /// Versioned generated-wire convention.
    pub convention: String,
    /// Original full canonical request hash, not a displaced surrogate identity.
    pub primary_request_hash: String,
    /// Exact original ordered geometry.
    pub geometry: Geometry,
    /// Inner complete-energy gradient step, Bohr.
    pub gradient_step_bohr: f64,
    /// Outer gradient-difference Hessian step, Bohr.
    pub hessian_step_bohr: f64,
    /// Internal request/geometry/step binding.
    pub request_hash: String,
    /// Ordered +/- outer displacements, atom then Cartesian axis.
    pub evaluations: Vec<Evaluation>,
    /// Symmetric Cartesian Hessian, Hartree/Bohr², row-major nested arrays.
    pub hessian_hartree_per_bohr2: Vec<Vec<f64>>,
    /// Internal Hessian and ordered evaluation binding.
    pub native_hash: String,
    /// Largest absolute component of the actual primary complete-energy gradient.
    /// A diagnostic, not a minimum-character or physical-accuracy certificate.
    pub max_gradient_hartree_per_bohr: f64,
    /// Binding of full primary/gradient/properties/status/uncertainty data.
    pub primary_payload_hash: String,
    /// Binding of ordered cube names/text and optional Molden text.
    pub artifacts_hash: String,
    /// Binding of this journal, modes, thermochemistry and warnings.
    pub report_hash: String,
    /// Explicit scope and accuracy limitations.
    pub limitations: String,
}

#[cfg(test)]
mod tests {
    #[test]
    fn legacy_frequency_wire_is_unchanged_and_unknown_fields_are_additive() {
        let old = serde_json::json!({"wavenumbers":[],"imaginary":0,
            "zero_point_energy":0.0,"step":0.005,"asymmetry":0.0,
            "translational_residual":0.0,"rigid":[0.0,0.0,0.0]});
        let parsed: super::super::result::FrequencyBlock =
            serde_json::from_value(old.clone()).unwrap();
        assert!(parsed.retained.is_none());
        assert_eq!(serde_json::to_value(parsed).unwrap(), old);
        let mut future = old.clone();
        future["future_field"] = serde_json::json!(true);
        let parsed: super::super::result::FrequencyBlock = serde_json::from_value(future).unwrap();
        assert_eq!(serde_json::to_value(parsed).unwrap(), old);
    }
}
