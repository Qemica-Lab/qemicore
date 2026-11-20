//! Additive retained Cartesian optimization provenance, not cache authenticity.
use super::{interaction_nuclear::Geometry, result::Energies};
use serde::{Deserialize, Serialize};

/// Actual native Cartesian settings, in Hartree/Bohr atomic units.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "InteractionOptimizationControls")
)]
pub struct Controls {
    /// Maximum accepted cycles.
    pub max_cycles: usize,
    /// Maximum projected gradient threshold, Hartree/Bohr.
    pub max_force: f64,
    /// RMS projected gradient threshold, Hartree/Bohr.
    pub rms_force: f64,
    /// Maximum displacement threshold, Bohr.
    pub max_displacement: f64,
    /// RMS displacement threshold, Bohr.
    pub rms_displacement: f64,
    /// Initial trust radius, Bohr.
    pub trust_radius: f64,
    /// Maximum trust radius, Bohr.
    pub max_trust: f64,
}

/// Held native coordinate; atoms are zero-based, targets use explicit units.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum Constraint {
    /// Bond length constraint.
    Bond {
        /// Ordered zero-based atoms.
        atoms: [usize; 2],
        /// Target length, Bohr.
        target_bohr: f64,
    },
    /// Angle at the middle atom.
    Angle {
        /// Ordered zero-based atoms.
        atoms: [usize; 3],
        /// Target angle, radians.
        target_radians: f64,
    },
    /// Dihedral about the middle bond.
    Dihedral {
        /// Ordered zero-based atoms.
        atoms: [usize; 4],
        /// Target dihedral, radians.
        target_radians: f64,
    },
}

/// Original recipe plus exact requested start; not a fabricated trial job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Request {
    /// Original canonical request identity.
    pub primary_request_hash: String,
    /// Actual starting coordinates before constraint enforcement.
    pub start: Geometry,
    /// Complete-energy central-difference displacement, Bohr.
    pub step_bohr: f64,
    /// Native optimizer controls.
    pub controls: Controls,
    /// Explicit native held-coordinate targets.
    pub constraints: Vec<Constraint>,
    /// Binding of the original request, start and native controls.
    pub native_hash: String,
}

/// One actual native energy/gradient evaluation, including rejected trials.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "InteractionOptimizationEvaluation")
)]
pub struct Evaluation {
    /// Exact ordered geometry used for this evaluation.
    pub geometry: Geometry,
    /// Complete energy including requested correlation.
    pub energy: Energies,
    /// Cartesian complete-energy gradient, Hartree/Bohr, in atom order.
    pub gradient: Vec<[f64; 3]>,
    /// Binding of full native primary payload and reference.
    pub primary_hash: String,
    /// Binding of all six complete-energy displacements per atom.
    pub stencil_hash: String,
    /// Actual reference convention.
    pub reference: String,
    /// Actual full density/overlap binding.
    pub density_hash: String,
    /// Native geometry/energy/gradient/primary/stencil evaluation binding.
    pub native_hash: String,
}

/// One accepted cycle, indexed into the complete evaluation journal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct Cycle {
    /// Index of this cycle's accepted evaluation.
    pub accepted: usize,
    /// Complete energy after this cycle, Hartree.
    pub energy: f64,
    /// Change from the previous accepted evaluation, Hartree.
    pub energy_change: f64,
    /// Largest projected gradient, Hartree/Bohr.
    pub max_force: f64,
    /// RMS projected gradient, Hartree/Bohr.
    pub rms_force: f64,
    /// Largest displacement, Bohr.
    pub max_displacement: f64,
    /// RMS displacement, Bohr.
    pub rms_displacement: f64,
    /// Final trust radius of this cycle, Bohr.
    pub trust_radius: f64,
    /// Rejected evaluations preceding the accepted one in this cycle.
    pub rejected: usize,
    /// Whether the native BFGS update was applied.
    pub hessian_updated: bool,
}

/// Complete bounded native trajectory and its actual final result/artifacts.
/// Hashes bind data; only complete independent native replay proves cache reuse.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "json-schema",
    schemars(rename = "InteractionOptimizationJournal")
)]
pub struct Journal {
    /// Versioned wire convention.
    pub convention: String,
    /// Exact recipe, start, controls and constraints.
    pub request: Request,
    /// Actual evaluations, initial constrained state first, including rejections.
    pub evaluations: Vec<Evaluation>,
    /// Accepted cycles; initial evaluation has index zero even with no cycles.
    pub cycles: Vec<Cycle>,
    /// Full internal native trajectory binding.
    pub native_hash: String,
    /// Freshly recomputed final evaluation, equal to the last accepted one.
    pub final_evaluation_hash: String,
    /// Native BFGS residual-energy diagnostic, absent when unconverged.
    /// This is not a rigorous energy-error bound or minimum certificate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual_energy: Option<f64>,
    /// Binding of the actual final primary, gradient, properties and status.
    pub final_payload_hash: String,
    /// Binding of ordered cube names/text and optional Molden text.
    pub artifacts_hash: String,
    /// Typed wire and optimization summary binding.
    pub report_hash: String,
    /// Explicit physical-accuracy and branch-continuity exclusions.
    pub limitations: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinary_optimization_wire_is_unchanged_and_accepts_future_fields() {
        let old = serde_json::json!({"sought":"minimum","converged":true,"cycles":0,
            "symbols":["He"],"geometry":[[0.0,0.0,0.0]],"max_force":0.0,"rms_force":0.0,
            "max_displacement":0.0,"rms_displacement":0.0,"energy_change":0.0,"initial_energy":-2.8});
        let parsed: super::super::result::OptimizationBlock =
            serde_json::from_value(old.clone()).unwrap();
        assert!(parsed.retained.is_none());
        assert_eq!(serde_json::to_value(&parsed).unwrap(), old);
        let mut future = old.clone();
        future["future_field"] = serde_json::json!(true);
        let parsed: super::super::result::OptimizationBlock =
            serde_json::from_value(future).unwrap();
        assert_eq!(serde_json::to_value(parsed).unwrap(), old);
    }

    #[test]
    fn constraint_wire_pins_native_units_and_zero_based_atoms() {
        let value = Constraint::Bond {
            atoms: [0, 1],
            target_bohr: 1.4,
        };
        let encoded = serde_json::to_value(&value).unwrap();
        assert_eq!(
            encoded,
            serde_json::json!({"kind":"bond","atoms":[0,1],"target_bohr":1.4})
        );
        assert_eq!(
            serde_json::from_value::<Constraint>(encoded).unwrap(),
            value
        );
        for value in [
            Constraint::Angle {
                atoms: [0, 1, 2],
                target_radians: 1.2,
            },
            Constraint::Dihedral {
                atoms: [0, 1, 2, 3],
                target_radians: -1.4,
            },
        ] {
            assert_eq!(
                serde_json::from_str::<Constraint>(&serde_json::to_string(&value).unwrap())
                    .unwrap(),
                value
            );
        }
    }
}
