//! Additive metadata for explicit native SF-X2C-1e HF/KS jobs.

use serde::{Deserialize, Serialize};

pub mod frequency;
pub mod optimization;
pub mod resource;

/// Structural plan; none of these fields certifies physical basis suitability.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct X2cPlan {
    /// Opt-in full-space interacting Hamiltonian and SF/DF resource admission.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource: Option<resource::ResourcePlan>,
    /// Opt-in native harmonic admission and actual physical masses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequencies: Option<frequency::FrequencyPlan>,
    /// Explicit finite nuclear model/radii; omitted for legacy point jobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nuclei: Option<X2cNuclei>,
    /// Resolved density-functional/grid identity; absent on HF jobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ks: Option<X2cKsPlan>,
    /// Versioned Hamiltonian/SCF convention, independent of the result schema.
    pub convention: String,
    /// Hash of the actual normalized atom-attached original AO basis.
    pub basis_hash: String,
    /// Functions in the original recontracted basis.
    pub original_functions: usize,
    /// Shared primitive functions in the underlying Dirac problem.
    pub primitive_functions: usize,
}

/// Output-only nuclear metadata. Unlike strict job inputs, result readers ignore
/// future additive fields and retain unknown model labels for explicit handling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct X2cNuclei {
    /// `gaussian` for finite nuclear jobs in this build.
    pub model: String,
    /// RMS charge radii in Bohr, in molecule atom order.
    pub rms_radii_bohr: Vec<crate::units::Length>,
}

/// Numerical provenance, not a certified relativistic error budget.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct X2cResult {
    /// Opt-in scalar picture-changed Buckingham hexadecapole; absent by default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hexadecapole: Option<X2cHexadecapole>,
    /// Opt-in scalar picture-changed Buckingham octupole; absent by default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub octupole: Option<X2cOctupole>,
    /// Native full-space operator/frame/factor bindings for the resource report.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource: Option<resource::Resource>,
    /// Model-specific analytic Hessian and harmonic modes; never ordinary HF.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequencies: Option<frequency::Frequencies>,
    /// Complete native Cartesian trajectory and independently verified final state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimization: Option<optimization::Optimization>,
    /// Opt-in populations of the scalar picture-changed total density.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bader: Option<X2cBader>,
    /// Opt-in scalar picture-changed Buckingham quadrupole; absent by default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quadrupole: Option<X2cQuadrupole>,
    /// Opt-in analytic nuclear-gradient provenance; values are in `gradient`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gradient: Option<X2cGradient>,
    /// Opt-in scalar picture-changed electric dipole; absent for energy-only jobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dipole: Option<X2cDipole>,
    /// Generalized-KS spectrum and quadrature diagnostics; absent on HF jobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ks: Option<X2cKs>,
    /// Structural plan actually used.
    pub plan: X2cPlan,
    /// Hash of the electronic structural plan, h, S, mapping and large/small
    /// lifts; harmonic masses/admission are excluded.
    pub hamiltonian_hash: String,
    /// Speed of light in atomic units, pinned to CODATA 2018.
    pub speed_of_light_au: f64,
    /// Nuclear model: `point` or `gaussian`; finite radii are in `plan.nuclei`.
    pub nuclear_model: String,
    /// `ordinary-coulomb-exchange`; no two-electron picture change.
    pub two_electron_model: String,
    /// Actual ordinary two-electron build, `dense` or `direct`.
    pub fock: String,
    /// Gap separating the electronic and positronic branches, in Hartree.
    pub branch_gap: f64,
    /// Primitive metric-preservation residual, dimensionless.
    pub primitive_metric_residual: f64,
    /// Scaled primitive Dirac eigenproblem residual, dimensionless.
    pub primitive_eigen_residual: f64,
    /// Recontracted lifted-metric residual, dimensionless.
    pub molecular_metric_residual: f64,
    /// Whether physical relativistic basis suitability was validated; false.
    pub basis_suitability_validated: bool,
    /// Whether an orbital-Hessian analysis of this reference actually ran:
    /// true exactly when `stability` is present, false on every other job.
    pub stability_analyzed: bool,
    /// Opt-in orbital-Hessian evidence about the converged HF reference; absent
    /// unless `engine.stability.mode` was `check`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stability: Option<ScfStability>,
    /// Collinear or auxiliary determinant spin for UHF/ROHF/KS; absent for RHF.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin: Option<X2cSpin>,
    /// Explicit effective-Fock spectrum for ROHF, not physical frontier energies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rohf: Option<X2cRohf>,
}

/// Opt-in orbital-Hessian evidence about one converged Hartree–Fock reference,
/// published as `x2c.stability` and `ecp.stability`.
///
/// Curvature of the model energy at the returned determinant, one lowest
/// eigenvalue per examined class of orbital rotation. It is not a
/// ground-state, global-minimum or physical certificate, and nothing was
/// followed to a lower solution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ScfStability {
    /// Versioned analysis convention.
    pub convention: String,
    /// Reference family whose rotations were examined: `rhf`, `uhf` or `rohf`.
    pub family: String,
    /// `unstable` when an examined class has an eigenvalue below `-threshold`
    /// (a Ritz value bounds the lowest eigenvalue from above, so this holds
    /// with or without Davidson convergence); otherwise `unconverged` when a
    /// Davidson solve missed `tolerance`, so that the absence of an
    /// instability is not established; otherwise `stable`, which speaks for
    /// the `checked` classes only.
    pub status: String,
    /// How far below zero an eigenvalue must lie to count, in Hartree per
    /// squared radian; never negative. One value is compared with every
    /// class, whose parameters are not normalized alike (see
    /// [`ScfStabilityClass::lowest_eigenvalue`]).
    pub threshold: f64,
    /// Davidson residual tolerance.
    pub tolerance: f64,
    /// Davidson iteration limit, per class.
    pub max_iterations: u32,
    /// Whether every Davidson solve met `tolerance`.
    pub converged: bool,
    /// Classes examined, in the family's fixed order.
    pub checked: Vec<ScfStabilityClass>,
    /// Classes of this family that were not examined, by name.
    pub not_checked: Vec<String>,
}

/// One examined class of orbital rotation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ScfStabilityClass {
    /// `real` (the family's own rotations), `spin` (real spin-breaking, RHF
    /// only), `complex` (imaginary rotations) or `spin-flip`.
    ///
    /// `spin-flip` is the non-collinear class on `uhf` and `rohf`. On `rhf` it
    /// is the imaginary triplet alone: the non-collinear rotations of a closed
    /// shell are the real triplet and the imaginary one, so there that
    /// question is answered by `spin` and `spin-flip` together — its lowest
    /// eigenvalue is the lower of the two — and `spin-flip` is exactly half
    /// of `complex`, the same exchange-only operator in the other
    /// normalization.
    pub class: String,
    /// Lowest orbital-Hessian eigenvalue found, in Hartree per squared radian
    /// of the class's own parameters: on `rhf`, `real` and `complex` turn both
    /// spins by the angle while `spin` and `spin-flip` turn them oppositely by
    /// the angle over `√2`; on `uhf`, and for the `rohf` `spin-flip`, a
    /// parameter turns one spin-orbital pair; the `rohf` `real` and `complex`
    /// turn one spatial pair in both spins. The sign does not depend on this.
    /// Absent when the class has no rotation parameter at this occupation and
    /// basis, which leaves nothing to vary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lowest_eigenvalue: Option<f64>,
}

/// Scalar population analysis; neither a spin observable nor an accuracy bound.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct X2cBader {
    /// Versioned real-space scalar RKB density convention.
    pub convention: String,
    /// `fixed-decoupling-density-partition`, not a relaxed response.
    pub interpretation: String,
    /// Hash binding the supplied total matrix to the actual Hamiltonian hash.
    /// Structural cache checks cannot attest this witness without native replay.
    pub density_hash: String,
    /// Complete raw populations, unresolved assignments and refinement history.
    pub populations: super::bader::BaderResult,
}

/// Native stationary HF/KS nuclear derivative, including one-electron decoupling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct X2cGradient {
    /// Versioned stationary scalar-X2C-1e HF or auxiliary-AO-density KS convention.
    pub convention: String,
    /// `analytic-stationary-energy-derivative`, not a fixed-decoupling force.
    pub interpretation: String,
    /// Maximum stationary-functional energy reconstruction discrepancy, Ha.
    pub energy_consistency: f64,
    /// Maximum scaled differentiated primitive metric residual, dimensionless.
    /// Neither residual certifies physical gradient accuracy or SCF stability.
    pub metric_residual: f64,
}

/// Electric expectation with the same fixed one-electron X2C decoupling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct X2cDipole {
    /// Versioned scalar RKB property-operator transformation.
    pub convention: String,
    /// `fixed-decoupling-expectation`, not a field-energy derivative or response.
    pub interpretation: String,
    /// Trace of the spin-summed two-component density with its overlap.
    pub electron_count: f64,
    /// Nuclear minus electronic electric moment, at the nuclear charge centre.
    pub moment: super::result::DipoleBlock,
}

/// Buckingham quadrupole with the same fixed one-electron X2C decoupling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct X2cQuadrupole {
    /// Versioned scalar RKB second-moment transformation.
    pub convention: String,
    /// `fixed-decoupling-expectation`, not a relaxed field-gradient response.
    pub interpretation: String,
    /// Trace of the spin-summed density with its two-component overlap.
    pub electron_count: f64,
    /// Nuclear minus electronic Buckingham tensor at the nuclear charge centre.
    pub moment: super::result::QuadrupoleBlock,
}

/// Buckingham octupole with the same fixed one-electron X2C decoupling.
///
/// The electronic third moment is the trace of the two-component density with
/// the picture-changed operator: the full multiplicative moment lifted through
/// both the large and the restricted-kinetic-balance small component. The
/// tensor and origin follow the ordinary `props.octupole` definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct X2cOctupole {
    /// Versioned scalar RKB third/fourth-moment transformation.
    pub convention: String,
    /// `fixed-decoupling-expectation`, not a relaxed field-gradient response.
    pub interpretation: String,
    /// Trace of the spin-summed density with its two-component overlap.
    pub electron_count: f64,
    /// Nuclear minus electronic Buckingham tensor at the nuclear charge centre.
    /// It depends on that origin unless the charge, dipole and quadrupole vanish.
    pub moment: super::result::OctupoleBlock,
}

/// Buckingham hexadecapole with the same fixed one-electron X2C decoupling.
///
/// Picture-changed as [`X2cOctupole`] is; the tensor and origin follow the
/// ordinary `props.hexadecapole` definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct X2cHexadecapole {
    /// Versioned scalar RKB third/fourth-moment transformation.
    pub convention: String,
    /// `fixed-decoupling-expectation`, not a relaxed field-gradient response.
    pub interpretation: String,
    /// Trace of the spin-summed density with its two-component overlap.
    pub electron_count: f64,
    /// Nuclear minus electronic Buckingham tensor at the nuclear charge centre.
    /// It depends on that origin unless every lower moment vanishes.
    pub moment: super::result::HexadecapoleBlock,
}

/// Spin bookkeeping in the two-component collinear determinant, not a
/// picture-changed four-component spin measurement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct X2cSpin {
    /// `two-component-collinear-determinant/1` for UHF, or
    /// `two-component-rohf-spin-identity/1` for the ROHF S(S+1) identity, or
    /// `two-component-auxiliary-ks-determinant/1` for KS bookkeeping.
    pub convention: String,
    /// Number of occupied alpha orbitals.
    pub alpha_electrons: usize,
    /// Number of occupied beta orbitals.
    pub beta_electrons: usize,
}

/// Convention-labelled spectrum of the ROHF effective operator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct X2cRohf {
    /// Effective-Fock diagonal convention: `roothaan` or `davidson`.
    pub diagonal_convention: String,
    /// `effective-fock-not-ionization-energies` in this build.
    pub orbital_energy_interpretation: String,
    /// Effective-Fock eigenvalues in Hartree, in orbital order (closed, open,
    /// virtual). `roothaan`: ascending across all of them. `davidson`:
    /// ascending within each space; an open level, an eigenvalue of the
    /// `F_α` block, may lie below a closed one.
    pub effective_orbital_energies: Vec<f64>,
}

/// Structural and functional identity for native X2C KS jobs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct X2cKsPlan {
    /// Canonical functional name or custom mixture label.
    pub functional: String,
    /// Hash of the canonical functional specification, including ordered terms.
    pub functional_hash: String,
    /// Explicit resolved native quadrature controls, without a preset alias.
    pub grid: super::job::GridSpec,
    /// Unpruned upper bound used for admission, not a convergence certificate.
    pub max_points: usize,
    /// Conservative retained grid/table reservation, in bytes.
    pub grid_bytes: u64,
}

/// Auxiliary two-component KS diagnostics, not physical four-component properties.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct X2cKs {
    /// Versioned untransformed two-component AO-density approximation.
    pub density_model: String,
    /// Fraction multiplying ordinary exact exchange.
    pub exact_exchange: f64,
    /// Actual points retained after grid pruning/weight filtering.
    pub grid_points: usize,
    /// Quadrature integral of the auxiliary density, not an energy error bound.
    pub integrated_electrons: f64,
    /// XC energy at the returned density, in Hartree.
    pub xc_energy: f64,
    /// Generalized-KS eigenvalues are not ionization-energy estimates.
    pub orbital_energy_interpretation: String,
    /// Alpha energies in Hartree, occupied first and ascending within each
    /// occupied/virtual block; non-Aufbau spectra need not be globally ordered.
    pub alpha_orbital_energies: Vec<f64>,
    /// Beta energies in Hartree, with the same occupied-first block convention.
    pub beta_orbital_energies: Vec<f64>,
}

#[cfg(test)]
mod tests {
    use super::super::job::{JobSpec, NucleiSpec};
    use crate::units::Length;

    #[test]
    fn quadrupole_metadata_round_trips_and_accepts_additive_output_fields() {
        let text = r#"{"convention":"sf-x2c-rkb-second-moment/1","interpretation":"fixed-decoupling-expectation","electron_count":2.0,"moment":{"au":[[1.0,0.0,0.0],[0.0,-0.5,0.0],[0.0,0.0,-0.5]],"debye_angstrom":[[1.0,0.0,0.0],[0.0,-0.5,0.0],[0.0,0.0,-0.5]],"origin_bohr":[0.0,0.0,0.0]},"future_field":true}"#;
        let got: super::X2cQuadrupole = serde_json::from_str(text).unwrap();
        let repeated: super::X2cQuadrupole =
            serde_json::from_str(&serde_json::to_string(&got).unwrap()).unwrap();
        assert_eq!(got, repeated);
    }

    #[test]
    fn higher_moment_metadata_round_trips_and_accepts_additive_output_fields() {
        use crate::schema::result::{HexadecapoleBlock, OctupoleBlock};
        let mut third = [[[0.; 3]; 3]; 3];
        third[0][1][2] = 0.25;
        third[2][2][2] = -1.5;
        let octupole = super::X2cOctupole {
            convention: "sf-x2c-rkb-higher-moment/1".into(),
            interpretation: "fixed-decoupling-expectation".into(),
            electron_count: 2.0,
            moment: OctupoleBlock {
                au: third,
                debye_angstrom_squared: third,
                origin_bohr: [0.1, -0.2, 0.3],
            },
        };
        let mut value = serde_json::to_value(&octupole).unwrap();
        assert_eq!(value["moment"]["au"][2][2][2], -1.5);
        value["future_field"] = true.into();
        assert_eq!(
            serde_json::from_value::<super::X2cOctupole>(value).unwrap(),
            octupole
        );
        let mut fourth = [[[[0.; 3]; 3]; 3]; 3];
        fourth[0][0][1][1] = 0.125;
        let hexadecapole = super::X2cHexadecapole {
            convention: "sf-x2c-rkb-higher-moment/1".into(),
            interpretation: "fixed-decoupling-expectation".into(),
            electron_count: 2.0,
            moment: HexadecapoleBlock {
                au: fourth,
                debye_angstrom_cubed: fourth,
                origin_bohr: [0.; 3],
            },
        };
        let mut value = serde_json::to_value(&hexadecapole).unwrap();
        assert_eq!(value["moment"]["au"][0][0][1][1], 0.125);
        value["future_field"] = true.into();
        assert_eq!(
            serde_json::from_value::<super::X2cHexadecapole>(value).unwrap(),
            hexadecapole
        );
    }

    #[test]
    fn analytic_gradient_metadata_is_additive_and_round_trips() {
        let input = r#"{"convention":"sf-x2c-1e-stationary-hf-gradient/1","interpretation":"analytic-stationary-energy-derivative","energy_consistency":1e-12,"metric_residual":2e-13,"future_field":true}"#;
        let got: super::X2cGradient = serde_json::from_str(input).unwrap();
        let repeated: super::X2cGradient =
            serde_json::from_str(&serde_json::to_string(&got).unwrap()).unwrap();
        assert_eq!(got, repeated);
    }

    #[test]
    fn nuclear_schema_preserves_explicit_bohr_values_and_refuses_ambiguous_controls() {
        let mut job = JobSpec::from_json(r#"{"mol":{"geom":"He 0 0 0"}}"#).unwrap();
        assert!(
            serde_json::to_value(&job).unwrap()["method"]
                .get("nuclei")
                .is_none()
        );
        job.method.nuclei = Some(NucleiSpec::Gaussian {
            rms_radii_bohr: vec![Length::bohr(0.123_456_789_012_345)],
        });
        assert_eq!(JobSpec::from_json(&job.to_json().unwrap()).unwrap(), job);
        assert_eq!(JobSpec::from_toml(&job.to_toml().unwrap()).unwrap(), job);
        let value = serde_json::to_value(&job).unwrap();
        assert_eq!(value["method"]["nuclei"]["model"], "gaussian");
        assert_eq!(
            value["method"]["nuclei"]["rms_radii_bohr"][0],
            0.123_456_789_012_345
        );
        let output: super::X2cNuclei = serde_json::from_str(
            r#"{"model":"gaussian","rms_radii_bohr":[0.1],"future_field":true}"#,
        )
        .unwrap();
        assert_eq!(output.model, "gaussian");
        assert_eq!(output.rms_radii_bohr, vec![Length::bohr(0.1)]);
        for bad in [
            r#"{"model":"point","rms_radii_bohr":[0.1]}"#,
            r#"{"model":"gaussian","rms_radii_angstrom":[0.1]}"#,
            r#"{"model":"gaussian","rms_radii_bohr":[0.1],"isotope":"H-1"}"#,
            r#"{"model":"gaussian"}"#,
            r#"{"model":"uniform","rms_radii_bohr":[0.1]}"#,
        ] {
            assert!(serde_json::from_str::<NucleiSpec>(bad).is_err(), "{bad}");
        }
    }
}
