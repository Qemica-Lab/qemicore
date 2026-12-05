//! The capabilities document: what this build can do, as data.
//!
//! An agent choosing a method, a basis, a property or a Fock build should not
//! have to read the manual, and it should never learn about an engine from a
//! document older than the engine. So this is assembled at run time from the
//! same sources the engine dispatches on — the method cards compiled in by
//! `manual-gen` and gate-checked by `card-check`, the executor's own property
//! list, the basis library's registry, the resolver's auxiliary-set lists, and
//! the published error catalogue — and nothing here is typed twice.
//!
//! Served by `qemicore capabilities`; the document is a pure function of the
//! build, so two calls give the same bytes.

use qemicore_common::provenance::METHODS_JSON;
use qemicore_common::{QError, Result};
use serde_json::{Value, json};

use crate::execute::{PROPERTIES, code_catalogue_document};
use crate::settings::{JK_FITTING_SETS, RI_FITTING_SETS};

/// Schema identifier of the document this module produces.
pub const CAPABILITIES_SCHEMA: &str = "capabilities/0.1";

/// The document.
///
/// # Errors
/// Returns [`QError::Internal`] if the compiled-in method records or the code
/// catalogue fail to serialize, which would mean a generator bug rather than a
/// caller's mistake.
pub fn capabilities_document() -> Result<Value> {
    let methods: Value =
        serde_json::from_str(METHODS_JSON).map_err(|e| document_error("methods", &e))?;
    let codes =
        serde_json::to_value(code_catalogue_document()).map_err(|e| document_error("codes", &e))?;
    with_replay(with_active_bound(json!({
        "schema": CAPABILITIES_SCHEMA,
        "version": env!("CARGO_PKG_VERSION"),
        "engine": engine_capabilities(),
        "properties": PROPERTIES,
        "cache_verification": crate::store::audit::capabilities(),
        "analytic_polarizability": analytic_polarizability_capabilities(),
        "raman": raman_capabilities(),
        "named_isotopes": named_isotope_capabilities(),
        "isotope_spectrum": isotope_spectrum_capabilities(),
        "isotope_raman": isotope_raman_capabilities(),
        "isotope_thermochemistry": isotope_thermo_capabilities(),
        "hindered_rotors": rotor_capabilities(),
        "retained_interaction": crate::interaction::capabilities(),
        "active_correction": crate::resource_active_correction::capabilities(),
        "infrared": infrared_capabilities(),
        "rohf_gradients": crate::rohf_gradient::capabilities(),
        "analytic_frequencies": {
            "request": "engine.hessian_response = analytic", "requires": "frequencies; fixed-basis, full-rank, all-electron RHF/UHF/ROHF/HF or RKS/UKS via a functional; dense unscreened native integrals",
            "algorithm": crate::frequency_response::ALGORITHM,
            "algorithms": {"RHF": crate::frequency_response::ALGORITHM, "UHF": crate::frequency_response::UHF_ALGORITHM, "ROHF": crate::frequency_response::ROHF_ALGORITHM, "RKS": crate::frequency_response::RKS_ALGORITHM, "UKS": crate::frequency_response::UKS_ALGORITHM},
            "references": ["RHF", "UHF", "ROHF", "RKS", "UKS"],
            "rohf_convention": "roothaan; shared stationary orbitals and physical spin Focks",
            "result": "freq_analytic", "max_aos": 32, "max_atoms": 32, "max_shells": 32,
            "angular_momenta": ["s", "p", "d"], "max_primitives_per_shell": 12,
            "primary_scf_evaluations": 1, "hessian_displacement": false,
            "analytic_ir_reuses_primary_reference": true,
            "isotopes": true, "thermochemistry": true, "raman": "unscreened static CPHF/CPKS or finite field; nuclear mode differences",
            "ks": "actual functional and moving atom-attached grid; true GMRES residuals; fixed grid topology, occupations and full overlap rank",
            "external_runtime_required": false, "certified_error_bound": false,
            "default": "finite-difference; existing freq block"
        },
        "internal_optimization": {
            "request": "engine.opt.coordinates = internal; engine.opt.bonds = explicit 1-based edges",
            "algorithm": crate::internal_optimization::ALGORITHM,
            "result": "opt.internal", "default": "cartesian",
            "max_atoms": qemicore_opt::internal::MAX_ATOMS,
            "max_primitives": qemicore_opt::internal::MAX_PRIMITIVES,
            "max_cycles": qemicore_opt::internal::optimizer::MAX_CYCLES,
            "bond_perception": false, "linear_bends": true,
            "linear_bend_details": {"request": "engine.opt.linear_bends = framed",
                "algorithm": crate::internal_optimization::FRAMED_ALGORITHM,
                "frame_algorithm": qemicore_opt::internal::LINEAR_FRAME_ALGORITHM,
                "fixed_at_start": true, "physical_coverage_checked": true,
                "raw_rank_includes_orientation_gauge": true, "frame_resets": true,
                "fixed_without_reset_interval": true},
            "chart_resets": {"request":"engine.opt.reset_interval = positive accepted-cycle interval",
                "algorithm":crate::internal_optimization::RESET_ALGORITHM,
                "policy":crate::internal_optimization::RESET_POLICY,
                "max_interval":qemicore_opt::internal::optimizer::MAX_CYCLES,
                "frame_reselection":"linear_bends=framed; same initial graph and fragment links",
                "history":"scalar energy Hessian; fresh analytic Lagrangian curvature for constraints",
                "checkpoint_geometry_units":"Bohr", "cache_reconstructs_checkpoints":true,
                "singular_source_rescue":false, "default":"fixed chart; no resets"},
            "fragment_completion": true,
            "fragment_completion_details": {"request": "engine.opt.fragment_completion = distance",
                "algorithm": qemicore_opt::internal::fragments::ALGORITHM,
                "framed_algorithm": qemicore_opt::internal::fragments::FRAMED_ALGORITHM,
                "chemical_bond_perception": false, "fixed_at_start": true},
            "constraints": true,
            "constraint_details": {"request": "engine.opt.constraints",
                "algorithm": crate::internal_optimization::CONSTRAINED_ALGORITHM,
                "policy": crate::internal_optimization::CONSTRAINT_POLICY,
                "kinds": ["bond", "angle", "dihedral"],
                "analytic_rows": true, "initial_feasibility_before_energy": true,
                "dependent_rows": false, "coupled_free_held_fit": true},
            "saddles": false, "endpoint_refinement": false,
            "external_runtime_required": false, "certified_error_bound": false
        },
        "resp": resp_capabilities(),
        "periodic": periodic_capabilities(),
        "x2c": x2c_capabilities(),
        "ecp": ecp_capabilities(),
        "becke_populations": becke_capabilities(),
        "bond_orders": crate::bond_orders::capabilities(),
        "bader_populations": bader_capabilities(),
        "hirshfeld_i_populations": hirshfeld_i_capabilities(),
        "counterpoise": counterpoise_capabilities(),
        "error_estimators": error_estimator_capabilities(),
        "multipoles": multipole_capabilities(),
        "resource_encoding": resource_encoding_capabilities(), "resource_budget": resource_budget_capabilities(),
        "calibration": {
            "statuses": ["benchmark_only", "unverified", "out_of_domain"],
            "warning_codes": ["CALIBRATION_UNVERIFIED", "CALIBRATION_OUT_OF_DOMAIN"],
            "policy": "Nominal benchmark coverage is not certified job coverage. Unverified and out-of-domain transfers are heuristics; contract.met is a numerical planning verdict, while coverage_verified is false until applicability is validated. The contract's reference-rung model is held out and keyed by spin class from mol.mult: see error_estimators.spin_class_models."
        },
        "methods": methods,
        "basis_sets": qemicore_basis::library::available_bases(),
        "schemas": {
            "job": qemicore_common::schema::version::JOB_SCHEMA,
            "codes": qemicore_common::schema::version::CODES_SCHEMA,
            "result": qemicore_common::schema::version::RESULT_SCHEMA,
            "plan": qemicore_common::schema::version::PLAN_SCHEMA
        },
        "error_codes": codes,
    })))
}

/// The `replay` entry, added outside the literal above: one more member
/// there takes `json!` past the compiler's macro recursion limit.
fn with_replay(mut document: Value) -> Result<Value> {
    document["replay"] = crate::replay::capabilities()?;
    document["guardrails"] = crate::guardrails::capabilities();
    document["distributed"] = crate::distributed::capabilities();
    document["providers"] = crate::providers::capabilities(None);
    document["scheduler"] = crate::scheduler::capabilities();
    document["spectroscopy"] = crate::spectroscopy::capabilities();
    document["mp2_f12"] = crate::f12::capabilities();
    document["gw"] = crate::gw::capabilities();
    document["rpa"] = crate::rpa::capabilities();
    document["auto_auxiliary"] = crate::auto_auxiliary::capabilities();
    document["grid_scheme"] = crate::grid_scheme::capabilities();
    document["eri_kernel"] = crate::eri_kernel::capabilities();
    document["basis_correction"] = crate::basis_correction::capabilities();
    document["md"] = crate::md::capabilities();
    document["numerical_derivatives"] = crate::numerical_derivatives::capabilities();
    Ok(document)
}

fn with_active_bound(mut document: Value) -> Value {
    document["active_bound"] = crate::resource_active_bound::capabilities();
    document["coupled_cluster"] = crate::coupled_cluster::capabilities();
    document["correlated_reference"] = crate::reference::capabilities();
    document["multireference"] = crate::multireference::capabilities();
    document["field_dipole"] = crate::field_dipole::capabilities();
    document["mean_field"] = crate::mean_field::capabilities();
    document["excitations"] = crate::excitations::capabilities();
    document["environment"] = crate::environment::capabilities();
    document["dispersion"] = crate::dispersion::capabilities();
    document["mp2_variants"] = crate::mp2_variants::capabilities();
    document["double_hybrid"] = crate::double_hybrid::capabilities();
    document["density_corrected"] = crate::density_corrected::capabilities();
    document["mcpdft"] = crate::mcpdft::capabilities();
    document["answers"] = crate::answers::capabilities();
    document["lattice_model"] = crate::lattice_model::capabilities();
    document["anharmonic"] = crate::anharmonic::capabilities();
    document["hessian_controls"] = crate::hessian_controls::capabilities();
    document["optimization_scf_start"] = serde_json::json!({
        "request": "engine.opt.scf_start",
        "values": crate::settings::OPT_SCF_STARTS,
        "default": "guess: the job's configured guess at every geometry; not written back",
        "previous": "each evaluation's SCF starts from the occupied orbitals of the geometry evaluated before (guided driver: never-worse check, rerun from the guess); the same converged state to the SCF threshold, part of the identity",
        "applies_to": "task.prop = optimize and saddle on the analytic RHF/UHF/RKS/UKS gradient of an ordinary molecular job, in the gas phase or in an environment",
        "refused": "INVALID_INPUT naming the member: a finite-difference gradient, ROHF, a provider block, an accuracy target, and the ECP, X2C, interaction and periodic routes"
    });
    document["thermo_extended"] = crate::thermo_extended::capabilities();
    document["quantum"] = crate::quantum::capabilities();
    document["fchk"] = crate::fchk_export::capabilities();
    document["force_cost"] = crate::force_cost::capabilities();
    document["resource_costing"] = crate::resource_scheme::capabilities();
    document["resource_symmetry_shift"] = crate::resource_symmetry_shift::capabilities();
    document["fragmentation"] = crate::fragmentation::capabilities();
    document["graph"] = crate::graph::capabilities();
    document
}

fn rotor_capabilities() -> Value {
    json!({
        "request": "engine.thermo.rotors", "requires": "ordinary task.prop = frequencies",
        "result": "thermo.rotors", "method": crate::rotor_jobs::METHOD,
        "model_note": crate::rotor_jobs::MODEL_NOTE,
        "max_atoms": 128, "max_rotors": 64, "max_harmonics": 64,
        "max_cutoff": 128, "max_refinement_steps": 16,
        "mode_index": "zero-based original positive frequency",
        "inertia_unit": "electron-mass Bohr squared", "potential_unit": "Hartree",
        "automatic_torsion_or_inertia": false, "molecular_scans": false,
        "fresh_scan_jobs": {
            "request": "engine.thermo.rotor_scans", "result": "thermo.rotor_scans",
            "method": crate::rotor_jobs::scans::METHOD, "model_note": crate::rotor_jobs::scans::NOTE,
            "requires": "ordinary native analytic-frequency reference",
            "max_models": 8, "geometry": "explicit single-bridge rigid seeds; opt-in independently constrained relaxation",
            "automatic_assignment": false, "relaxed_scans": true,
            "relaxation": {
                "request": "engine.thermo.rotor_scans[].relaxation",
                "method": crate::rotor_jobs::scans::relaxed::METHOD,
                "model_note": crate::rotor_jobs::scans::relaxed::NOTE,
                "max_atoms": 32, "explicit_modes_and_divisors_required": false,
                "explicit_modes_required_without_model_path_matching": true,
                "explicit_divisors_required": true,
                "fresh_derivative_audit": true, "primary_reference_geometry_checked": true,
                "rigid_mode_matching": false, "rigid_joint_counting": false,
                "physical_accuracy_certified": false,
                "end_to_end_tested_references": ["RHF"], "verification_in_progress": false
            },
            "joint_counting": {
                "request": "engine.thermo.rotor_counting",
                "method": crate::rotor_jobs::scans::counting::METHOD,
                "matched_method": crate::rotor_jobs::scans::counting::MATCHED_METHOD,
                "model_note": crate::rotor_jobs::scans::counting::NOTE,
                "full_circle_individual_spectra": true,
                "whole_group_model_correspondence_required": true,
                "chemical_candidate_discovery": false, "physical_accuracy_certified": false,
                "end_to_end_tested_references": ["RHF"], "verification_in_progress": false
            },
            "mode_matching": {
                "request": "engine.thermo.rotor_matching",
                "method": crate::rotor_jobs::scans::matching::METHOD,
                "model_note": crate::rotor_jobs::scans::matching::NOTE,
                "default_tangent_source": "rigid-fragment",
                "model_path": rotor_model_path_capabilities(),
                "omit_mode_to_infer": true, "explicit_modes_are_assertions": true,
                "chemical_candidate_discovery": false, "physical_accuracy_certified": false,
                "end_to_end_tested_references": ["RHF"],
                "verification_in_progress": false
            },
            "end_to_end_tested_references": ["RHF"],
            "physical_accuracy_certified": false, "verification_in_progress": false
        },
        "physical_accuracy_certified": false, "external_resources_required": false,
        "verification_in_progress": false
    })
}

fn rotor_model_path_capabilities() -> Value {
    json!({
        "request": "engine.thermo.rotor_matching.tangent_source", "value": "model-path",
        "method": crate::rotor_jobs::scans::matching::PATH_METHOD,
        "model_note": crate::rotor_jobs::scans::matching::PATH_NOTE,
        "sources": ["rigid", "relaxed"], "max_rigid_atoms": 128, "max_relaxed_atoms": 32,
        "fresh_primary_derivatives_required_for_relaxed_sources": true,
        "primary_energy_and_complete_modes_checked": true,
        "source_evidence_retained": true, "full_fresh_cache_replay": true,
        "relaxed_joint_counting": false, "global_branch_proof": false,
        "chemical_candidate_discovery": false, "physical_accuracy_certified": false,
        "external_resources_required": false,
        "end_to_end_tested_references": ["RHF"], "verification_in_progress": false
    })
}

fn isotope_thermo_capabilities() -> Value {
    json!({
        "request": "engine.isotope_spectrum.thermo", "result": "freq_analytic.isotope_thermo",
        "method": crate::isotope_spectrum::thermo::METHOD,
        "native_method": qemicore_opt::isotope_spectra::thermo::METHOD,
        "model_note": crate::isotope_spectrum::thermo::NOTE,
        "requires": "complete isotope spectrum on ordinary native analytic-frequency job; engine.thermo conditions and scales; no isotope-dependent rotor replacements",
        "required_controls": ["rms_tolerance_bohr", "max_search_nodes", "max_group_order", "max_group_products", "max_action_applications", "hessian_relative_tolerance", "frequency_tolerance_cm1", "inertia_relative_tolerance", "energy_tolerance_hartree", "entropy_tolerance_hartree_per_kelvin", "max_symmetry_work"],
        "complete_species_stabilizers": true, "all_raw_component_corrections": true,
        "local_hessian_and_continuous_kernel_checks": true,
        "mixing_entropy": "once over complete proper-action species; no renormalization",
        "additional_scf_evaluations": 0, "full_fresh_cache_replay": true,
        "ordinary_cache_memory_planned": true, "full_audit_additional_memory": true,
        "primary_thermochemistry_unchanged": true,
        "spin_weights": false, "isotope_exchange_equilibrium": false,
        "physical_accuracy_certified": false, "external_resources_required": false,
        "end_to_end_tested_references": ["RHF", "UHF", "ROHF", "RKS", "UKS"],
        "standalone_worker_cache_audit_tested_references": ["RHF"],
        "verification_in_progress": false
    })
}

fn isotope_raman_capabilities() -> Value {
    json!({
        "request": "engine.isotope_spectrum.raman", "result": "freq_analytic.isotope_raman",
        "method": crate::isotope_spectrum::raman::METHOD,
        "native_method": qemicore_opt::isotope_spectra::raman::METHOD,
        "model_note": crate::isotope_spectrum::raman::NOTE,
        "requires": "complete sibling isotope_spectrum on a native analytic-frequency job",
        "required_controls": ["cartesian_step_bohr", "laser_wavelength_nm", "temperature_kelvin"],
        "additional_scf_evaluations": "6N; two fresh static responses per Cartesian coordinate",
        "analytic_nuclear_polarizability_derivative": false,
        "raw_displaced_response_evidence": true, "full_fresh_cache_replay": true,
        "ordinary_cache_memory_planned": true, "full_audit_additional_memory": true,
        "mixture_thermochemistry": false, "spin_weights": false,
        "physical_accuracy_certified": false, "external_resources_required": false,
        "end_to_end_tested_references": ["RHF", "UHF", "ROHF", "RKS", "UKS"],
        "standalone_worker_cache_audit_tested_references": ["RHF"],
        "verification_in_progress": false
    })
}

fn isotope_spectrum_capabilities() -> Value {
    json!({
        "request": "engine.isotope_spectrum", "result": "freq_analytic.isotope_spectrum",
        "method": crate::isotope_spectrum::METHOD,
        "native_method": qemicore_opt::isotope_spectra::METHOD,
        "model_note": crate::isotope_spectrum::NOTE,
        "requires": "ordinary native analytic-frequency job; inherits analytic_frequencies domain",
        "required_controls": ["max_isotopologues", "max_mode_work"],
        "max_isotopologues": qemicore_mol::isotope::mixture::MAX_ISOTOPOLOGUES,
        "max_source_atoms": qemicore_mol::isotope::mixture::MAX_ATOMS,
        "work_proxy": "K*(3N)^3; not measured FLOPs or elapsed time",
        "mass_dataset": qemicore_mol::isotope::DATASET,
        "abundance_dataset": qemicore_mol::isotope::abundance::DATASET,
        "normalization": qemicore_mol::isotope::mixture::NORMALIZATION,
        "data_license": "CC-BY-3.0; attribution required",
        "complete_ordered_assignments": true, "shared_primary_reference": true,
        "additional_scf_evaluations": 0, "cartesian_dipole_responses": "3N",
        "full_fresh_cache_replay": true, "ordinary_cache_memory_planned": true,
        "full_audit_additional_memory": true,
        "numerical_or_named_mass_overrides": "refused",
        "end_to_end_tested_references": ["RHF", "UHF", "ROHF", "RKS", "UKS"],
        "standalone_worker_cache_audit_tested_references": ["RHF"],
        "raman": false, "mixture_thermochemistry": false,
        "spin_weights": false, "uncertainty_propagation": false,
        "physical_accuracy_certified": false, "external_resources_required": false,
        "verification_in_progress": false
    })
}

fn named_isotope_capabilities() -> Value {
    json!({
        "request": "engine.thermo.isotopes", "requires": "task.prop = frequencies",
        "method": crate::isotopes::METHOD, "dataset": qemicore_mol::isotope::DATASET,
        "entries": qemicore_mol::isotope::ENTRY_COUNT, "labels": "canonical Symbol-A; one per input atom; matching element",
        "result": "thermo.isotopes", "license": "CC-BY-3.0",
        "numerical_mass_conflicts": "refused; redundant exact agreement allowed",
        "natural_abundances": false, "uncertainty_propagation": false,
        "external_resources_required": false, "verification_in_progress": false
    })
}

fn uniform_preparation_capabilities() -> Value {
    json!({
            "path": "task.encoding.uniform_preparation", "default": null,
            "required": ["root_bits", "conditional_bits"], "minimum": 3, "maximum": 64,
            "applies_to": ["single-factorization", "double-factorization"],
            "method": qemicore_resource::encoding::uniform_encoding::METHOD,
            "cost_method": qemicore_resource::encoding::uniform_cost::METHOD,
            "diagnostics": "resource.encodings[].uniform_preparation",
            "budget": "separate uniform-only numeric bound at fixed normalization and scalar restoration; QPE allowance unchanged",
            "automatic_allocation": false,
            "incompatible_controls": ["sf_allocation", "df_allocation"],
            "complete_circuit_accuracy_certified": false
    })
}

fn resource_budget_capabilities() -> Value {
    json!({
        "path": "resource.budget", "encodings_path": "resource.encodings[].budget",
        "omissions": "resource.budget_omits; on all-electron and retained-interaction jobs repeated in resource.budget.omitted after any enclosed scope statements, on ECP and X2C jobs resource.budget.omitted carries the route's scope statement",
        "total": "refused: the logical error is always unestimated, so the budget names omissions and has no total or overall confidence label",
        "precision_is_dominant": "compares the estimated terms only; an omitted contribution is not compared; always false and not a comparison with task.active_space.diagnostic = enclosed and on ECP, X2C and retained-interaction jobs",
        "terms": ["QPE precision", "factorization rank when engine.cholesky_threshold is set", "active-space diagnostic when task.active_space is set", "basis incompleteness when a correlated ladder ran"],
        "native_ao_source_enclosure": {
            "method": qemicore_resource::budget::active_subspace::gaussian::METHOD,
            "api": "qemicore_resource::budget::active_subspace::gaussian::run",
            "job_binding": false,
            "scope": "outward-rounded S, T, V and unscreened ERI endpoints of a stored s-type Gaussian basis read as exact binary64 values, and a one-norm bound on the distance of supplied AO arrays from them; native API only: no job field reaches it and it removes the earlier-AO-generation omission from no job",
            "max_ao": qemicore_resource::budget::active_subspace::gaussian::MAX_AO,
            "max_primitives_per_function": qemicore_resource::budget::active_subspace::gaussian::MAX_PRIMITIVES,
            "max_nuclei": qemicore_resource::budget::active_subspace::gaussian::MAX_NUCLEI,
            "unsupported": ["p and higher shells", "finite nuclei, relativistic operators and effective core potentials", "basis-set, normalization and geometry provenance", "physical orbital orthonormality"],
            "physical_accuracy_certified": false
        },
        "basis_term": {
            "request": "method.method = MP2 with a bracketed correlation-consistent ladder in method.basis, for example cc-pV[DT]Z; task.prop = resource",
            "record": "resource.basis",
            "hamiltonian_basis": "the ladder's largest rung; nothing encoded is extrapolated",
            "minus_ha": "last Hartree-Fock increment + |extrapolated - largest-rung MP2 correlation energy| + the extrapolation's residual",
            "plus_ha": 0.0,
            "confidence": "Heuristic",
            "min_rungs": 2,
            "ladders": "cc-pV[...]Z with an ascending bracket of at least two of D, T, Q",
            "changes_cost_or_allocation": false,
            "omitted_with_reason": ["one basis set", "a Hartree-Fock ladder", "task.active_space.diagnostic = enclosed", "ECP, X2C and retained-interaction resource jobs"],
            "calibrated": false,
            "rigorous_bound": false
        }
    })
}

fn resource_encoding_capabilities() -> Value {
    json!({
        "uniform_preparation": uniform_preparation_capabilities(),
        "sf_allocation": crate::resource_allocation::capabilities(),
        "df_allocation": crate::resource_df_allocation::capabilities(),
        "df_rotation_precision": {
            "path": "task.encoding.df_rotation_precision", "default": false,
            "method": qemicore_resource::encoding::df_rotation::METHOD,
            "diagnostics": "resource.encodings[].df_rotation_precision",
            "scope": "finite-root-weighted native nearest-dyadic-turn orbital replacement, separate from coefficient error; fixed scalar restoration; no uniform-state, gate-synthesis or roundoff certificate",
            "automatic_rotation_width": true,
            "allocation": "uses the actual selected DF row; rotation error is included in the searched allowance when task.encoding.df_allocation declares min_rotation_bits, max_rotation_bits or uniform_preparation; preparation search enables orbital accounting and defaults omitted orbital-width endpoints to 3 and 64"
        },
        "sparsity_analysis": crate::resource_sparsity::capabilities(),
        "requires": {"task.prop": "resource", "engine.cholesky_threshold": "positive finite"},
        "spectral_diagnostic": crate::resource_spectral::capabilities(),
        "coefficient_bits": {
            "path": "task.encoding.coefficient_bits", "minimum": 1,
            "maximum": qemicore_resource::encoding::MAX_PRECISION_BITS,
            "default": qemicore_resource::encoding::DEFAULT_COEFFICIENT_BITS,
            "applies_to": ["single-factorization", "double-factorization", "tensor-hypercontraction"]
        },
        "rotation_bits": {
            "path": "task.encoding.rotation_bits", "minimum": 3,
            "maximum": qemicore_resource::encoding::MAX_PRECISION_BITS,
            "default": qemicore_resource::encoding::DEFAULT_ROTATION_BITS,
            "applies_to": ["double-factorization", "tensor-hypercontraction"]
        },
        "thc": {
            "path": "task.encoding.thc", "default": null,
            "objectives": ["factors", "integrals"], "default_objective": "factors",
            "integral_objective": "normalized full ordered-pair ERI Frobenius residual via residual-factor Gram contractions; not factor residual or an energy target",
            "rank": "required leaf count, or search ceiling when replacement_target_ha is set; spatial orbitals <= rank <= n(n+1)/2 in the actual full/active basis",
            "replacement_target_ha": "optional positive finite THC-only replacement allowance in Hartree; search every integer rank from the actual spatial dimension to rank, recording met or exhausted outcome",
            "max_iterations": qemicore_resource::thc::Settings::default().max_iterations,
            "residual_target": qemicore_resource::thc::Settings::default().residual_target,
            "gradient_tolerance": qemicore_resource::thc::Settings::default().gradient_tolerance,
            "metric_cutoff": qemicore_resource::thc::Settings::default().metric_cutoff,
            "diagnostics": "resource.encodings[].thc_fit",
            "energy_budget_convention": "fixed normal-ordered h; prior terms plus THC factor replacement and one coefficient-only Numeric term; no fixed-T-prime substitution or finite-coefficient recentering",
            "energy_offset_convention": "nonorthogonal-thc/1; amplification identity is zero",
            "automatic_rank_selection": true,
            "chemical_accuracy_certified": false
        },
        "precision_policy": qemicore_resource::encoding::FINITE_PRECISION_OMISSION,
        "coefficient_precision": crate::resource_precision::capabilities(),
        "thc_coefficient_precision": crate::resource_thc::precision::capabilities(),
        "thc_rotation_precision": crate::resource_thc::rotation::capabilities(),
        "thc_preparation": crate::resource_thc::preparation::capabilities(),
        "thc_allocation": crate::resource_thc::allocation::capabilities(),
        "joint_allocation": crate::resource_joint::capabilities(),
        "logical_counts": crate::resource_counts::capabilities(),
        "factory_optimization": crate::resource_factory_optimization::capabilities(),
        "heterogeneous_optimization": crate::resource_factory_optimization::heterogeneous::capabilities(),
        "energy_budget": {
            "applies_to": ["single-factorization", "double-factorization"],
            "path": "resource.encodings[].budget",
            "convention": "fixed T-prime, fixed nuclear/core constants",
            "terms": ["prior factorization", "QPE precision", "active-space diagnostic when selected", "basis incompleteness when a correlated ladder ran", "normal-ordering one-body shift", "DF reconstructed-factor replacement", "SF nested coefficient precision", "DF nested spectral coefficient precision"],
            "overall_accuracy_certified": false
        },
        "energy_offset": {
            "applies_to": ["single-factorization", "double-factorization"],
            "path": "resource.encodings[].energy_offset",
            "convention": "amplified-sf-df/1",
            "nuclear_and_core_included": true,
            "amplification_identity_included": true,
            "circuit_compilation": false,
            "finite_precision_certified": false
        },
        "magic_state_factory": {
            "path": "resource.encodings[].factory",
            "model": "serial-15-to-1/1",
            "alternative_model": "resource.factory_model = \"cultivation\" (status \"cultivated\"; see resource_costing)",
            "runtime_statistic": "expectation including rejected batches",
            "legacy_data_only_counts_preserved": true,
            "hardware_accuracy_certified": false,
            "routing_included": false
        },
        "parallel_magic_state_factory": {
            "request": "task.encoding.parallel_factory",
            "path": "resource.encodings[].parallel_factory",
            "model": qemicore_resource::factory::parallel::METHOD,
            "factories": {"min": 1, "max": 4, "required": true},
            "optional_controls": ["injection_error", "target_failure", "max_levels", "max_distance", "toffoli_steps", "error_rate", "cycle_seconds", "threshold", "prefactor"],
            "defaults": "native factory settings, device and surface-code defaults; all controls canonicalized and recorded",
            "applies_to": ["single-factorization", "double-factorization", "tensor-hypercontraction"],
            "schedule": "independent retries, round-robin assignments, fresh four-state barrier before each Toffoli",
            "runtime_statistic": "lower and upper bounds on expectation, not deadlines or quantiles",
            "serial_scenario_preserved": true,
            "hardware_accuracy_certified": false,
            "routing_included": false,
            "preparation_consumption_overlap": false
        }
    })
}

fn engine_capabilities() -> Value {
    json!({
        "name": "native-md",
        "determinism": "strong/fp64",
        "fock_builds": ["dense", "df", "direct"],
        "fitted_by_default_above_functions": crate::settings::FITTED_ABOVE,
        "remediated_codes": crate::remediation::REMEDIATED_CODES,
        "auxiliary_sets": {
            "coulomb_exchange": JK_FITTING_SETS,
            "correlation": RI_FITTING_SETS,
        },
    })
}

fn infrared_capabilities() -> Value {
    json!({
        "requires": {"task.prop": "frequencies"},
        "finite_difference": {"enable": "engine.ir_step", "result": "freq.infrared", "dipoles_per_positive_mode": 2},
        "analytic_hessian_results": {"analytic_ir": "freq_analytic.infrared", "finite_difference_ir": "freq_analytic.infrared_finite_difference", "additional_analytic_ir_scfs": 0},
        "analytic": {
            "enable": {"engine.ir_response": "analytic"}, "result": "freq.infrared_analytic",
            "algorithm": crate::infrared_response::ALGORITHM,
            "algorithms": {"RHF": crate::infrared_response::ALGORITHM, "UHF": crate::infrared_response::UHF_ALGORITHM, "ROHF": crate::infrared_response::ROHF_ALGORITHM, "RKS": crate::infrared_response::RKS_ALGORITHM, "UKS": crate::infrared_response::UKS_ALGORITHM},
            "references": ["RHF", "UHF", "ROHF", "RKS", "UKS"], "fock": "dense",
            "ks_primary_density_absolute_tolerance": crate::infrared_response::PRIMARY_DENSITY_TOLERANCE,
            "ks_primary_energy_tolerance_hartree": crate::infrared_response::PRIMARY_ENERGY_TOLERANCE,
            "ks_residual": "true-relative-gmres-orbital-equation",
            "ks_functional_grid": "actual canonical functional/mixture and primary grid; explicit XC geometry response",
            "uhf_primary_density_absolute_tolerance": crate::infrared_response::PRIMARY_DENSITY_TOLERANCE,
            "uhf_primary_energy_tolerance_hartree": crate::infrared_response::PRIMARY_ENERGY_TOLERANCE,
            "rohf_primary_density_absolute_tolerance": crate::infrared_response::PRIMARY_DENSITY_TOLERANCE,
            "rohf_primary_energy_tolerance_hartree": crate::infrared_response::PRIMARY_ENERGY_TOLERANCE,
            "max_atoms": 32, "max_aos": 32, "angular_momenta": ["s", "p", "d"], "max_primitives_per_shell": 12,
            "screening_threshold": 0.0, "full_overlap_rank_required": true,
            "reference_scf_convergence": qemicore_scf::cphf::directional::molecular::CONVERGENCE,
            "additional_scfs": "one reused reference, zero with no positive modes",
            "responses_per_positive_mode": 1, "dipole_displacement": null, "fixed_origin_bohr": [0,0,0],
            "hessian": "numerical by default; bounded native analytic RHF/UHF/ROHF/RKS/UKS with engine.hessian_response = analytic",
            "global_stability_certified": false, "calibrated_intensity_uncertainty": false,
            "rohf_convention": "roothaan; both primary spin densities and energy must match the unscreened response reference",
            "unsupported": ["ir_step with analytic", "DF", "direct", "ROHF plus functional", "X2C", "ECP models", "task.target"]
        }
    })
}

fn raman_capabilities() -> Value {
    json!({
        "requires": {"task.prop": "frequencies", "engine.raman_step": "finite 1e-5..=0.05"},
        "electronic_response": ["static-rhf-cphf", "static-uhf-cphf", "static-rohf-cphf", "static-rks-cpks", "static-uks-cpks", "static-finite-field"],
        "ks_algorithm": crate::ks_response::ALGORITHM,
        "ks_raw_responses": "freq.raman.kohn_sham: positive-mode order, +step then -step",
        "ks_relative_residual_tolerance": qemicore_scf::cpks::TOLERANCE,
        "nuclear_derivative": "central differences of symmetric static electronic response",
        "analytic_hessian": true,
        "analytic_hessian_domain": "opt-in bounded native RHF/UHF/ROHF/RKS/UKS via engine.hessian_response",
        "laser_dependent": true, "global_stability_certificate": false,
        "intensity": {
            "request": "engine.raman_intensity",
            "required_controls": ["laser_wavelength_nm", "temperature_kelvin"],
            "method": qemicore_opt::raman::METHOD,
            "geometry": crate::raman_intensity::GEOMETRY,
            "units": "m^2/sr", "conventions": ["power", "photon"],
            "additional_scf_evaluations": 0, "external_resources_required": false,
            "verification_in_progress": false,
            "scope": "static off-resonant double-harmonic vibrational envelopes; no resonance, broadening or measured counts"
        },
        "open_shell_hf_algorithm": crate::open_response::ALGORITHM,
        "open_shell_hf_diagnostics": "freq.raman.hartree_fock",
        "open_shell_hf_residual": "CG recurrence, not independently recomputed",
        "unsupported": ["ROHF-DFT", "correlated response", "X2C response", "task.target"]
    })
}

fn analytic_polarizability_capabilities() -> Value {
    json!({
        "references": ["RHF", "UHF", "ROHF", "RKS", "UKS"],
        "response": "static spin-independent one-electron",
        "fock_builds": ["dense", "direct", "df"],
        "xc_kernel": true,
        "xc_scope": "native registered functionals and mixtures, fixed basis/grid",
        "ks_algorithm": crate::ks_response::ALGORITHM,
        "ks_raw_tensor": "polarizability.kohn_sham.raw_au; field-row convention",
        "ks_residual_tolerance": qemicore_scf::cpks::TOLERANCE,
        "x2c_picture_change": false,
        "global_stability_certified": false,
        "requires": "stationary reference; HF requires positive CG search curvature; KS requires true GMRES residual convergence, not positive curvature"
    })
}

fn error_estimator_capabilities() -> Value {
    json!({
        "default": qemicore_uq::estimator::empirical::IMPLEMENTATION,
        "rust_trait": "qemicore_uq::ErrorEstimator",
        "dispatch": "qemicore_uq::estimator::estimate",
        "lookup": ["method", "basis", "quantity", "system_class", "residual_units", "coverage"],
        "provenance": "calibration.estimator on each benchmark-derived energy term",
        "external_runtime_required": false,
        "automatic_system_classifier": false,
        "job_coverage_certified": false,
        "geometry_envelope_screen": geometry_envelope_capabilities(),
        "spin_class_models": crate::contract::classes::capabilities(),
        "optional_models_loaded_automatically": false,
        "learned_rung": crate::learned_rung::capabilities(),
        "explicit_split_calibration": {
            "control": "task.split_calibration.artifact",
            "artifact_schema": "split-calibration/1",
            "input": "inline object; complete native replay before consumption; no file/provider lookup",
            "scope": "pinned ordinary all-electron single-basis full-space energy jobs",
            "method_keys": ["RHF", "UHF", "ROHF", "RKS-<functional>", "UKS-<functional>", "RMP2", "UMP2"],
            "quantity": "same-basis total energy",
            "units": "hartree",
            "effect": "replaces only method-energy term; other terms and omissions preserved",
            "provenance": "calibration.split_artifact and calibration.estimator",
            "job_transfer": "heuristic/unverified; class and reference labels are assertions",
            "job_coverage_certified": false
        },
        "native_dft_ladder": {
            "functionals": ["SVWN", "PBE", "BLYP", "PBE0", "B3LYP"],
            "basis": "6-31G*", "species": 32, "reactions": 21,
            "reference": "MP2/cc-pV[DT]Z",
            "dataset": "data/benchmarks/dft-ladder-reactions.json",
            "timing": "fixed-default-grid observed upper-envelope heuristic, not a future bound",
            "job_coverage_certified": false
        }
    })
}

/// The bonded-distance screen, from the constants and the vendored envelopes
/// it runs on: what it compares, against which molecules, and what passing it
/// does not establish.
fn geometry_envelope_capabilities() -> Value {
    use crate::contract::envelope;
    let populations: serde_json::Map<String, Value> = envelope::document()
        .into_iter()
        .flat_map(|document| document.populations.iter())
        .map(|(name, population)| {
            (
                name.clone(),
                json!({
                    "source_file": population.source_file,
                    "molecules": population.molecules,
                    "atoms_max": population.atoms_max,
                    "ratio_min": population.ratio_min,
                    "ratio_max": population.ratio_max,
                    "closest": population.closest.species,
                    "widest": population.widest.species,
                    "element_pairs": population.pairs.len()
                }),
            )
        })
        .collect();
    json!({
        "rule": envelope::RULE,
        "quantity": "each minimum-spanning-tree edge of the geometry: separation over the sum of the two covalent radii",
        "radii": envelope::RADII,
        "artifact": envelope::FILE,
        "populations": populations,
        "applies_to": {
            envelope::FULL_CI: "the MP2 method term wherever the full-CI statistic is transferred (the ordinary executor's energy jobs), in plans and results; MP2 through engine.interaction carries no full-CI term and is not screened",
            envelope::W4_11: "accuracy-contract terms measured against W4-11, at every rung, from the input geometry before any SCF; for a job that moves the atoms (prop=optimize and the like) that is the starting structure, not the one the energy is reported at"
        },
        "contract_screens_final_structure": false,
        "not_applied_to": "contract level terms measured against the ladder's own MP2/cc-pV[DT]Z reference; recorded as not applied",
        "outside": "out_of_domain, with the atom pair, its separation, its ratio and the range in calibration.reasons",
        "inside": "status unchanged (never raised); a necessary condition on bonded distances only",
        "not_screened": ["single atom", "element without a tabulated radius", "more atoms than max_atoms"],
        "max_atoms": envelope::MAX_ATOMS,
        "roundoff_relative": envelope::ROUNDOFF,
        "raises_status": false,
        "changes_widths": false,
        "validates_geometry": false,
        "single_reference_diagnostic": false,
        "job_coverage_certified": false
    })
}

fn document_error(what: &str, error: &serde_json::Error) -> QError {
    QError::Internal {
        location: "capabilities_document".into(),
        message: format!("{what}: {error}"),
    }
}

fn counterpoise_capabilities() -> Value {
    json!({
        "request": "task.counterpoise.fragments",
        "method": crate::counterpoise::METHOD,
        "requires": "Explicit complete disjoint zero-based atom partition, charges summing to the complex charge and valid nonempty fragment occupations; fixed-geometry single-basis energy job",
        "references": ["RHF", "UHF", "ROHF", "KS", "all-electron MP2"],
        "limits": {
            "atoms": crate::counterpoise::MAX_ATOMS,
            "orbital_functions": crate::counterpoise::MAX_FUNCTIONS,
            "unpruned_ks_grid_points": crate::counterpoise::MAX_POINTS
        },
        "unsupported": ["density fitting", "frozen core", "FNO", "target/time-budget selection", "CBS ladders", "fragment relaxation"],
        "external_runtime_required": false,
        "absolute_uncertainty_bound": false,
        "result": "counterpoise; ordinary complex energy and uncertainty unchanged"
    })
}

fn hirshfeld_i_capabilities() -> Value {
    json!({
        "request": "task.charges = hirshfeld-i",
        "method": crate::hirshfeld_i::METHOD,
        "density": "scf-spin-summed",
        "controls": "task.hirshfeld_i; independent task.charge_grid",
        "references": "embedded molecular basis; native RHF/ROHF integer ions with explicit Aufbau/Hund multiplicity and analytic spherical averaging",
        "reference_electrons": "Z-2..Z+2, restricted to 0..20; unavailable ions and extrapolation are refused",
        "external_atomic_data_required": false,
        "limitations": "No atomic-term search, free-anion binding, charge-accuracy certificate or implicit CM5 correction. Iteration limits and typed unavailable references are reported explicitly."
    })
}

fn bader_capabilities() -> Value {
    json!({
        "request": "task.charges = bader", "grid": "task.bader (independent of engine.grid)",
        "method": crate::bader::METHOD, "result": "props.bader",
        "association": "every maximum-plateau sample inside exactly one atom radius; boundary/ambiguous/multiple maxima unresolved",
        "unresolved_charge": "null; raw basin populations retained", "renormalized": false,
        "per_atom_accuracy_certified": false, "external_atomic_data_required": false,
        "periodic": false, "picture_changed_x2c": true,
        "x2c_result": "x2c.bader.populations", "x2c_spin_populations": false,
        "max_atoms": 128, "max_points": qemicore_props::bader::MAX_POINTS, "max_reported_basins": 4096,
        "convergence": {"request": "task.bader_convergence", "method": crate::bader::convergence::METHOD,
            "independent_box_spacing": true, "max_rounds": 8, "explicit_controls_required": true,
            "nonconverged_cache_reuse": false,
            "cache_reuse_scope": "ordinary and fixed-provider metadata checks; automatic families require complete native replay and preserve the actual stop",
            "continuum_accuracy_certified": false},
        "warning_codes": ["BADER_UNAVAILABLE", "BADER_ASSIGNMENT_INCOMPLETE", "BADER_NOT_CONVERGED"]
    })
}

fn ecp_resource_capabilities() -> Value {
    json!({"convention": crate::ecp::resource::CONVENTION,
            "factory_scenarios": {
                "controls": ["task.encoding.parallel_factory", "task.encoding.factory_optimization", "task.encoding.heterogeneous_optimization"],
                "scope": "additional independent native expectation models over every final paired SF/DF/THC row; preserve joint logical winners, budgets and legacy serial reports; no routed/pipelined hardware or energy-accuracy certificate",
                "maximum_payload_bytes": 64 << 20,
                "cache_policy": "full native recomputation and exact scientific comparison including losing histories",
                "external_runtime": false},
            "space": "complete valence spatial space; unrestricted uses alpha frame for both spins",
            "factor_projection": "explicit Hermitian part; raw/projected hashes and entry change recorded; actual reconstruction enters budget",
            "encodings": ["SF", "DF"], "precision_hartree": [1e-12, 1.0], "cholesky_threshold": [1e-12, 1e-2],
            "controls": ["task.precision", "engine.cholesky_threshold", "task.encoding.coefficient_bits", "task.encoding.rotation_bits", "task.encoding.df_rotation_precision", "task.encoding.uniform_preparation", "task.encoding.sf_allocation", "task.encoding.df_allocation"],
            "results": ["ecp.plan.resource", "ecp.resource", "resource"],
            "active_space": {"methods": ["ECP-RHF", "ECP-RKS"], "selections": ["window", "natural", "entropy", "avas"],
                "convention": "native-paired-restricted-active-resource/1", "diagnostic": "same-sized canonical-window outside-MP2 heuristic; KS denominators are not a KS energy correction",
                "correlated_diagnostic": {"option": "task.active_space.diagnostic=nevpt2", "convention": "native-paired-restricted-nevpt2-resource/2",
                    "input": "bare full selected valence operator, including reference-inactive excitations; electronic energies without effective-ion scalar",
                    "budget": "absolute correction replaces outside-MP2 heuristic; classical/KS energy and encoded target unchanged",
                    "max_full_orbitals": crate::resource_active_correction::MAX_FULL_ORBITALS,
                    "max_cas_determinants": qemicore_corr::casci::MAX_DETERMINANTS,
                    "cas_determinants_scope": "the reference sector and every active sector with up to two electrons added or removed"},
                "enclosed_diagnostic": {"option": "task.active_space.diagnostic=enclosed", "requires": "construction=enclosed-hermitian",
                    "thc": {"option": "task.encoding.thc", "convention": "native-paired-restricted-enclosed-thc-resource/1",
                        "objectives": ["factors", "integrals"], "rank": "n <= rank <= n(n+1)/2, at most 36",
                        "controls": ["thc_rotation_precision", "thc_preparation_bits"], "preparation_widths": [3, 64],
                        "scope": "actual complete paired active factors; fitted THC J/K correction; coefficient-only point diagnostics or explicit orbital source enclosure and optional flagged preparation; native ascending point replacement-rank search; independent SF/DF controls",
                        "precision_allocation": {"option": "task.encoding.thc_allocation",
                            "convention": "native-paired-restricted-enclosed-thc-allocation/1",
                            "scope": "complete coefficient/orbital/preparation widths and optional independent-fit rank window; actual paired prior and all original active factors; downward QPE and full history/cache replay",
                            "joint_representation_selection": true}},
                    "joint_allocation": {"option": "task.encoding.joint_allocation",
                        "convention": "native-paired-restricted-enclosed-joint-allocation/1",
                        "method": crate::resource_joint::PAIRED_METHOD,
                        "requires": "bit-identical positive targets; explicit SF/DF preparation search windows",
                        "maximum_payload_bytes": 64 << 20,
                        "scope": crate::resource_joint::PAIRED_CONVENTION},
                    "convention": "native-paired-restricted-enclosed-resource/2", "source": "actual exactly symmetric bare AO arrays and complete selected AO frame",
                    "factor_residual": "outward actual active-tensor minus Hermitian-factor products; distinct active-frame binding",
                    "df_allocation": {"option": "task.encoding.df_allocation",
                        "convention": "native-paired-restricted-enclosed-df-allocation/1",
                        "requires": "explicit orbital accounting; no fixed top-level preparation",
                        "scope": "complete threshold/coefficient/orbital and optional nested preparation family; actual paired prior, downward QPE, complete history/cache replay; independent SF coexistence"},
                    "sf_allocation": {"option": "task.encoding.sf_allocation",
                        "convention": "native-paired-restricted-enclosed-sf-allocation/1",
                        "scope": "complete prefix/coefficient and optional nested preparation family; original paired source, downward QPE, full history/cache replay; DF unchanged"},
                    "uniform_preparation": {"option": "task.encoding.uniform_preparation", "widths": [3, 64],
                        "convention": "native-paired-restricted-enclosed-uniform-resource/1",
                        "scope": "fixed native SF/DF preparation costs; outward composition for SF and explicit-angle DF only"},
                    "sf_operator": "actual finite-table SF discrepancy and explicit outward source-to-encoded correction; ideal non-coefficient operations",
                    "df_operator": {"option": "task.encoding.df_rotation_precision=true",
                        "convention": "native-paired-restricted-enclosed-df-resource/1",
                        "scope": "actual integer-table/angle DF discrepancy and outward source composition; replaces four overlapping terms once"},
                    "max_full_orbitals": 8, "max_full_determinants": 4096, "larger_frames": "refused without truncation",
                    "scope": "finite-input active/factor/SF and opt-in finite-angle DF comparisons; earlier AO generation, physical accuracy and full circuits not certified"},
                "open_shell": crate::ecp::resource::open_shell_capabilities(),
                "core": "additional doubly occupied valence orbitals, separate from the removed ECP core and effective-ion scalar"},
            "unsupported": ["open-shell natural/entropy/AVAS selection and open-shell diagnostics", "enclosed frames above eight orbitals or 4096 determinants", "THC or joint allocation outside restricted enclosed construction", "spectral/sparsity diagnostics", "routed or pipelined physical factory layouts"],
            "uncertainty_omission": crate::ecp::resource::OMISSION})
}

/// The opt-in thermochemistry of a route that reuses the ordinary RRHO kernel.
fn rrho_capabilities(route: &crate::x2c::frequencies::thermo::Route, masses: &str) -> Value {
    json!({
        "method": route.method,
        "result": format!("{}.frequencies.thermochemistry", route.name),
        "plan": format!("{}.frequencies.thermochemistry", route.name),
        "enable": "any of engine.thermo.temperature, pressure, entropy, frequency_scale, zpe_scale, thermal_scale, entropy_scale on a frequency job; masses alone request no thermochemistry",
        "defaults": {"temperature_kelvin": qemicore_common::units::STANDARD_TEMPERATURE_KELVIN,
            "pressure_pascal": qemicore_common::units::STANDARD_PRESSURE_PASCAL, "entropy": "harmonic"},
        "entropy_models": ["harmonic", "quasi-rrho"],
        "kernel": "the ordinary route's rigid-rotor/harmonic-oscillator ideal-gas correction and result block",
        "frequencies": "the job's own harmonic wavenumbers, unscaled unless the caller supplies a scale",
        "masses": masses,
        "symmetry_number": "rotational, from the mass-preserving point group at the strict tolerance",
        "electronic": "reference spin multiplicity only",
        "nonpositive_modes": "refused with the frequencies retained",
        "unrepresentable_conditions": "positive finite conditions at which the kernel has no finite correction are refused with the frequencies retained",
        "block_masses_u": "explicit engine.thermo.masses_u only, as in the ordinary block; the masses used are in the frequency plan",
        "refusal_warning_code": route.refused, "warning_code": route.warning,
        "low_frequency_warning_code": "THERMO_LOW_FREQUENCY",
        "optimization_verification": false,
        "unsupported": ["named isotopes", "isotope mixtures", "rotor replacements and scans", "anharmonic corrections", "low-lying electronic states"],
        "physical_accuracy_certified": false,
        "uncertainty_omission": route.omission})
}

/// Kept out of the route's own document, which is at the macro's depth limit.
fn ecp_verification_capabilities() -> Value {
    json!({"control": "engine.opt.verify", "default": false,
        "metadata": "ecp.optimization.verification", "hessian_response": "analytic",
        "convention": crate::ecp::optimization::VERIFICATION_CONVENTION,
        "def2": {"hessian_response": "finite-difference", "hessian_step": "engine.hessian_step (default 5e-3 Bohr)",
            "convention": crate::ecp::optimization::GENERAL_VERIFICATION_CONVENTION,
            "additional_scfs": "1 + 6N (the def2 frequency job at the final geometry)"},
        "methods": crate::ecp::METHODS, "additional_scfs": 1,
        "inherits": "every refusal of the paired frequency route at the final geometry; a refused or cancelled check fails the job after the search and publishes none of it",
        "admission": "the frequency job's quote on the starting geometry, added before any SCF; a final-geometry quote above it is refused by name",
        "masses": "tabulated H-Rn most-abundant-isotope masses (Fe included) or explicit engine.thermo.masses_u, accepted only with verification",
        "energy_agreement_ha": 1e-7, "gradient_agreement_ha_per_bohr": 2e-8,
        "full_cartesian_stationarity": true, "strictly_positive_non_rigid_modes": true,
        "constrained_lagrangian_curvature": false, "physical_minimum_certificate": false,
        "warning_code": crate::ecp::optimization::VERIFICATION_WARNING,
        "uncertainty_omission": crate::ecp::optimization::VERIFICATION_OMISSION})
}

fn ecp_capabilities() -> Value {
    json!({
        "methods": crate::ecp::METHODS, "properties": ["energy", "gradient", "optimize", "dipole", "quadrupole", "octupole", "hexadecapole", "polarizability", "frequencies", "resource"],
        "correlated_methods": {"methods": crate::ecp::correlation::METHODS, "pairs": ["def2-SVP", "def2-TZVP", "LANL2DZ", "LANL2DZ+6-31G"], "properties": ["energy", "gradient", "optimize", "frequencies", "dipole", "polarizability"], "derivatives": "numerical and finite-field: ecp.def2.numerical_derivatives", "detail": "ecp.def2.correlation"},
        "multireference_methods": {"methods": crate::ecp::multireference::METHODS, "pairs": ["def2-SVP", "def2-TZVP", "LANL2DZ", "LANL2DZ+6-31G"], "properties": ["energy", "gradient", "optimize", "frequencies", "dipole", "polarizability"], "derivatives": "numerical and finite-field, one state: ecp.def2.numerical_derivatives", "detail": "ecp.def2.multireference"},
        "resource": ecp_resource_capabilities(),
        "properties_scope": "All families support energy/gradient/optimize/dipole/quadrupole/octupole/hexadecapole and frequencies within their distinct boundaries (an analytic Hessian on the LANL2DZ pairs, central differences of analytic gradients on the def2 pairs, ecp.def2.frequencies); KS uses the molecular grid's reviewed metadata (H-La, Hf-Rn); paired KS on Fe is energy only; the static valence polarizability requires engine.response = analytic and is ECP-RHF/UHF/ROHF only on the LANL2DZ pairs, all five methods on the def2 pairs (ecp.def2.polarizability)",
        "frequencies": {"methods": ["ECP-RHF", "ECP-UHF", "ECP-ROHF", "ECP-RKS", "ECP-UKS"], "hessian_response": "analytic",
            "conventions": {"ECP-RHF": crate::ecp::frequencies::RHF_CONVENTION, "ECP-UHF": crate::ecp::frequencies::CONVENTION, "ECP-ROHF": crate::ecp::frequencies::ROHF_CONVENTION,
                "ECP-RKS": crate::ecp::frequencies::RKS_CONVENTION, "ECP-UKS": crate::ecp::frequencies::UKS_CONVENTION},
            "rohf_conventions": ["roothaan", "davidson"], "rohf_default_convention": "roothaan",
            "results": ["ecp.plan.frequencies", "ecp.frequencies"],
            "convergence": 1e-11, "max_iterations": {"ECP-RHF": 200, "ECP-UHF": 256, "ECP-ROHF": 256, "ECP-RKS": 256, "ECP-UKS": 256}, "linear_dependency_threshold": 1e-10,
            "diis_space": 8, "screening_threshold": 0.0, "mixed_tolerance": 1e-10,
            "scf_evaluations": 1, "numerical_electronic_derivatives": false,
            "masses": "Tabulated H-Rn most-abundant-isotope masses (Fe included) or explicit engine.thermo.masses_u",
            "raw_radial_evidence": "All directional value/first and unordered-pair value/first/mixed raw-term comparisons",
            "spectroscopy": {"ir_response": "analytic", "additional_scfs": 0,
                "fixed_origin_bohr": [0.0, 0.0, 0.0], "responses": "one per positive normal mode",
                "raw_diagnostics": "ecp.frequencies.infrared", "raman": false,
                "convention_suffix": "-frequencies-ir/1"},
            "thermochemistry": rrho_capabilities(&crate::ecp::frequencies::thermo::ROUTE, "tabulated H-Rn most-abundant-isotope masses (Fe included) or explicit engine.thermo.masses_u; effective ion charges are never masses"),
            "ks": {"actual_functional_grid": true, "second_order_xc_tables": true, "mixed_xc_evaluations": "9N^2 ordered traversals", "residual_convention": "true-relative-gmres-orbital-equation", "core_density_correction": false},
            "uncertainty_omissions": {"ECP-RHF": crate::ecp::frequencies::OMISSION.replace("UHF", "RHF"), "ECP-UHF": crate::ecp::frequencies::OMISSION, "ECP-ROHF": crate::ecp::frequencies::OMISSION.replace("UHF", "ROHF"), "ECP-RKS": crate::ecp::frequencies::OMISSION.replace("UHF", "RKS"), "ECP-UKS": crate::ecp::frequencies::OMISSION.replace("UHF", "UKS")}},
        "ks": {"methods": ["ECP-RKS", "ECP-UKS"], "properties": ["energy", "gradient", "dipole", "quadrupole", "octupole", "hexadecapole", "optimize", "frequencies", "resource"],
            "elements": ["H", "He", "Na", "Cl", "Fe"], "grid_metadata_boundary": "H-La and Hf-Rn (the molecular grid's reviewed data)",
            "iron": {"properties": crate::ecp::ks::IRON_PROPERTIES, "property_functionals": crate::ecp::ks::IRON_PROPERTY_FUNCTIONALS, "property_functionals_with_follow": crate::ecp::ks::IRON_FOLLOW_FUNCTIONALS, "validation": "LANL2DZ Fe3+ (d5 sextet) and Fe8+ (closed 3s2 3p6) energies in PBE and B3LYP, and the FeCl2+ sextet's energy, analytic gradient, dipole and quadrupole in PBE and, with engine.stability.mode = follow, in B3LYP, against PySCF 2.13 fed the same pair (tests/fixtures/ecp-ks)", "refused": "octupole and hexadecapole, optimization, frequencies and resource estimates (no Fe reference for them); gradients and moments in any functional but PBE, or B3LYP with engine.stability.mode = follow (unfollowed, the B3LYP SCF stops FeCl2+ on a saddle); the neutral Fe quintet's state depends on the SCF path", "functionals_validated": ["PBE", "B3LYP"]},
            "functionals": ["SVWN", "PW92", "PBE", "PBE0", "B3LYP", "BLYP"], "custom_xc": true,
            "stability": {"methods": ["ECP-UKS"], "tasks": ["energy", "dipole", "quadrupole", "gradient"], "modes": ["check", "follow"], "default": "off", "convention": crate::ecp::ks::stability::CONVENTION, "family": "uks", "classes": ["real"], "not_checked": ["complex", "spin-flip"], "hessian": "hybrid-scaled UHF orbital Hessian plus the functional's density kernel", "follow": "rotate along the lowest mode by follow_step (default 0.5 rad) and re-converge; a return to the saddle keeps it and doubles the step to at most 1 rad; max_follows attempts; only descents count", "validation": "LANL2DZ FeCl2+ B3LYP: saddle at -0.085 found, followed to PySCF's state within 9.7e-9 Eh on the same grid; PBE state stable"},
            "grid": {"radial": [1, 90], "odd_angular_degree": [5, 41]},
            "level_shift_ha": [0.0, 1.0], "default_level_shift_ha": 0.0,
            "density_model": qemicore_dft::ecp::DENSITY_MODEL,
            "results": ["ecp.plan.ks", "ecp.ks"],
            "optimization": {"request_convention": "native-paired-valence-ks-optimization/1",
                "convention": "paired-ecp-valence-ks-cartesian-optimization/1",
                "coordinates": "cartesian", "gradients": "actual native KS analytic gradients",
                "max_cycles": 256, "all_trials_recorded": true, "independent_final_replay": true,
                "fixed_functional_grid_and_shift": true, "minimum_verified": false},
            "electric_moments": {"results": ["ecp.dipole", "ecp.quadrupole", "ecp.octupole", "ecp.hexadecapole"],
                "request_convention": "native-paired-valence-ks-moments/1",
                "convention": qemicore_props::ecp::CONVENTION,
                "density": "actual returned KS alpha plus beta density, without normalization or HF fallback",
                "origin": "physical nuclear charge centre",
                "core_response": false, "physical_accuracy_certified": false},
            "gradient": {"results": ["gradient", "ecp.gradient"],
                "convention": crate::ecp::ks::GRADIENT_CONVENTION,
                "xc_basis_and_grid_response": true, "numerical_fallback": false,
                "convergence": 1e-11, "max_iterations": 256,
                "memory": "complete native molecular gradient peak including retained grid/XC/Hessians and all parallel sampling scratch, plus public result/parser/cache envelopes"},
            "core_density_correction": false, "external_runtime": false,
            "uncertainty_omission": qemicore_dft::ecp::OMISSION},
        "pair": "LANL2DZ", "elements": ["Na", "Cl", "Fe"], "max_atoms": 4,
        "composite": {"pair": "LANL2DZ+6-31G", "ecp_elements": ["Na", "Cl", "Fe"],
            "all_electron_elements": ["H", "He"], "all_electron_basis": "6-31G",
            "data_hash": qemicore_basis::ecp_library::entries()[1].data_hash,
            "core_electrons": {"H": 0, "He": 0, "Na": 10, "Cl": 10, "Fe": 10},
            "arbitrary_assignments": false},
        "max_aos": 32, "external_runtime": false,
        "metadata_limits": "Fe takes the tabulated most-abundant-isotope mass unless engine.thermo.masses_u is given; isotope-specific data stay H-Ar and refuse Fe by name. DFT-grid metadata reach Rn (Ce-Lu excepted); paired ECP-RKS/UKS on Fe is admitted for energy only (validated against PySCF), its other properties refused by name. Paired jobs use core guesses: the all-electron SAD configuration does not describe a valence-only atom.",
        "electric_moments": {"results": ["ecp.dipole", "ecp.quadrupole", "ecp.octupole", "ecp.hexadecapole"],
            "convention": qemicore_props::ecp::CONVENTION, "origin": "physical nuclear charge centre",
            "model": "valence density plus effective point ions with frozen spherical cores",
            "higher_moments": crate::ecp::properties::higher_capabilities(),
            "uncertainty_omission": crate::ecp::properties::OMISSION},
        "polarizability": crate::ecp::polarizability::capabilities(),
        "data_hash": qemicore_basis::ecp_library::entries()[0].data_hash,
        "data_license": "BSD-3-Clause", "required_notices": "data/basis/LICENSE.BSE",
        "exponent_ratio": 65536, "scaled_displacement": 256,
        "radial_tolerance": 1e-10, "derivative_tolerance": 1e-10,
        "radial_rounds": 2, "core_electrons_per_atom": 10,
        "core_electrons_per_atom_scope": "LANL2DZ only; the composite uses its explicit per-element core_electrons map",
        "cache_native_replay_required": true, "physical_accuracy_certified": false,
        "warning_code": crate::ecp::WARNING, "uncertainty_omission": crate::ecp::OMISSION,
        "rohf_conventions": ["roothaan", "davidson"],
        "optimization": {"coordinates": "cartesian", "max_cycles": 256,
            "constraints": ["bond", "angle", "dihedral"], "gradients": "analytic",
            "all_trials_recorded": true, "independent_final_replay": true, "minimum_verified": false,
            "harmonic_verification": ecp_verification_capabilities()},
        "unsupported": ["paired KS gradients, moments, optimization, frequencies and resources on Fe", "core-density corrections", "internal-coordinate optimization", "constrained-surface curvature and minimum certificates", "saddle search", "moments above the hexadecapole and field-relaxed moments", "Kohn-Sham polarizability on the LANL2DZ pairs, finite-field polarizability of the mean-field methods (ECP-HF and ECP-KS take the analytic response; the correlated and multireference methods take the finite-field one), frequency-dependent polarizability, core polarization, hyperpolarizability and other response properties", "esp cubes, fchk and exports outside energy/dipole/quadrupole jobs", "periodic", "arbitrary all-electron/ECP assignments beyond LANL2DZ+6-31G and the def2 families", "spin-orbit"],
        "stability_analysis": crate::x2c::stability::capabilities("ecp"),
        "exports": crate::ecp::exports::capabilities(),
        "def2": crate::ecp::general::capabilities()
    })
}

fn x2c_active_space_capabilities() -> Value {
    json!({"methods":["X2C-RHF","X2C-RKS"],
                "selections":["window","natural","entropy","avas"],
                "diagnostic":"same-sized canonical-window outside-MP2 heuristic, not a rotated-space error bound",
                "electronic_core_folding":true,"enclosed":true,"nevpt2":true,
                "diagnostics":["mp2","nevpt2","enclosed"],
                "enclosed_convention":crate::x2c::resource::ENCLOSED_CONVENTION,
                "enclosed_requires":"task.active_space.construction=enclosed-hermitian",
                "enclosed_source":qemicore_corr::ao2mo::x2c::source::CONVENTION,
                "enclosed_report":["resource.active_space.bound","x2c.resource.active.ao_source_hash"],
                "enclosed_limits":{"full_orbitals":8,"full_determinants":4096},
                "enclosed_scope":"exact finite binary64 AO model against the actual constructed active operator; factorization and encoding rows are not enclosed unless an x2c.resource.families option is requested",
                "nevpt2_energies":"electronic only, full selected bare-operator frame; reference-inactive excitations included",
                "nevpt2_limits":{"full_orbitals":crate::resource_active_correction::MAX_FULL_ORBITALS,
                    "cas_determinants":qemicore_corr::casci::MAX_DETERMINANTS,
                    "cas_determinants_scope":"the reference sector and every active sector with up to two electrons added or removed"},
                "open_shell":crate::x2c::resource::open_shell_capabilities()})
}

fn x2c_capabilities() -> Value {
    json!({
        "method": crate::x2c::METHOD,
        "methods": [crate::x2c::METHOD, crate::x2c::UHF_METHOD, crate::x2c::ROHF_METHOD, crate::x2c::RKS_METHOD, crate::x2c::UKS_METHOD],
        "ks_density_model": qemicore_dft::x2c::DENSITY_MODEL,
        "ks_functionals": ["SVWN", "PW92", "PBE", "PBE0", "B3LYP", "BLYP"],
        "ks_custom_components": qemicore_dft::functional::mixture::COMPONENTS,
        "ks_grid_domain": {"radial": [1,90], "odd_angular_degree": [5,41]},
        "ks_uncertainty_omission": qemicore_dft::x2c::OMISSION,
        "properties": ["energy", "dipole", "quadrupole", "octupole", "hexadecapole", "gradient", "optimize", "frequencies", "resource"], "fock_builds": ["dense", "direct"],
        "resource": {"task_prop":"resource", "convention":crate::x2c::resource::CONVENTION,
            "metadata":"x2c.resource", "plan":"x2c.resource", "report":"resource",
            "scf_evaluations":1, "atoms":[1,4], "spatial_orbitals":[2,32],
            "frames":["complete shared", "complete alpha for both spins"],
            "encodings":["single-factorization","double-factorization"],
            "active_space":x2c_active_space_capabilities(),
            "controls":["task.precision","engine.cholesky_threshold","task.encoding.coefficient_bits","task.encoding.rotation_bits"],
            "families":crate::x2c::resource::family_capabilities(),
            "cache_policy":"complete native reference/operator/factor/cost replay before bounded lookup",
            "cache_payload_limit_bytes":crate::x2c::resource::PAYLOAD_BYTES,
            "external_runtime":false, "ks_xc_operator":false, "two_electron_picture_change":false,
            "precision_is_dominant":false, "uncertainty_omission":crate::x2c::resource::OMISSION,
            "unsupported":crate::x2c::resource::UNSUPPORTED},
        "frequencies": {"task_prop":"frequencies", "hessian_response":"analytic",
            "metadata":"x2c.frequencies", "plan":"x2c.frequencies", "scf_evaluations":1,
            "native_families":["X2C-RHF","X2C-UHF","X2C-ROHF","X2C-RKS","X2C-UKS"],
            "explicit_masses_u":true, "hessian_displacements":false,
            "cache_policy":"complete native reference/Hessian/mode and requested IR replay before bounded lookup",
            "infrared":{"enable":{"engine.ir_response":"analytic"},
                "result":"x2c.frequencies.harmonic.infrared", "raw_diagnostics":"x2c.frequencies.infrared",
                "plan":"x2c.frequencies.infrared", "additional_scfs":0,
                "responses_per_positive_mode":1, "fixed_origin_bohr":[0,0,0],
                "dipole_displacements":false, "picture_change":"complete nuclear operator and density response",
                "uncertainty_omission":crate::x2c::frequencies::infrared::OMISSION},
            "raman":false, "minimum_verified":false,
            "thermochemistry":rrho_capabilities(&crate::x2c::frequencies::thermo::X2C, "tabulated H-Rn masses or explicit engine.thermo.masses_u; masses never set nuclear charge radii"),
            "uncertainty_omission":crate::x2c::frequencies::OMISSION},
        "optimization": {"task_prop":"optimize", "metadata":"x2c.optimization",
            "convention":crate::x2c::optimization::CONVENTION, "coordinates":"cartesian",
            "gradient":"native analytic", "max_cycles":256, "max_atoms":32,
            "constraints":["bond","angle","dihedral"], "complete_trials":true,
            "independent_final_replay":true, "cache_policy":"complete native trajectory replay before bounded lookup",
            "minimum_verified":false, "external_runtime":false,
            "harmonic_verification":{"control":"engine.opt.verify", "default":false,
                "metadata":"x2c.optimization.verification", "hessian_response":"analytic",
                "full_cartesian_stationarity":true, "strictly_positive_non_rigid_modes":true,
                "constrained_lagrangian_curvature":false, "physical_minimum_certificate":false}},
        "bader": {"request": "task.charges = bader", "result": "x2c.bader",
            "convention": qemicore_props::x2c::density::METHOD,
            "density": crate::bader::x2c::DENSITY,
            "interpretation": crate::x2c::bader::INTERPRETATION,
            "controls": ["task.bader", "task.bader_convergence"],
            "cache_payload_limit_bytes": crate::x2c::bader::CACHE_PAYLOAD_BYTES,
            "cache_storage_admission_bytes": crate::x2c::bader::CACHE_STORAGE_BYTES,
            "additional_scf_solves": 0, "physical_spin_populations": false,
            "ks_energy_model_changed": false, "accuracy_certified": false,
            "nonconverged_cache_reuse": false, "verification_in_progress": false},
        "electric_quadrupole": {"result": "x2c.quadrupole", "convention": qemicore_ints::relativistic::x2c::picture_change::SECOND_MOMENT_CONVENTION,
            "tensor": "Buckingham: (3 M - identity trace(M))/2", "units": ["e Bohr^2", "Debye angstrom"],
            "origin": "centre of nuclear charge", "interpretation": "fixed-decoupling-expectation",
            "additional_memory_bytes": qemicore_props::x2c::WORKSPACE_BYTES,
            "relaxed_field_gradient_response": false, "two_electron_picture_change": false,
            "accuracy_certified": false, "verification_in_progress": false},
        "electric_higher_moments": crate::x2c::higher_moments::capabilities(),
        "nuclear_gradient": {"methods": [crate::x2c::METHOD, crate::x2c::UHF_METHOD, crate::x2c::ROHF_METHOD, crate::x2c::RKS_METHOD, crate::x2c::UKS_METHOD],
            "task_prop": "gradient", "result": "gradient", "metadata": "x2c.gradient",
            "convention": qemicore_scf::x2c::gradient::CONVENTION,
            "ks_convention": qemicore_scf::x2c::gradient::KS_CONVENTION,
            "ks_xc_basis_and_grid_response": true,
            "ks_additional_memory": "native derivative workspace plus 160 * max_points * original_functions + 2 MiB",
            "method": "analytic", "units": "Hartree/Bohr", "decoupling_response": true,
            "fixed_contractions_and_radii": true, "additional_scf_solves": 0,
            "additional_memory_bytes": qemicore_scf::x2c::gradient::WORKSPACE_BYTES,
            "additional_memory_bytes_scope": "HF; KS adds the grid-dependent allowance above",
            "atoms": [1,32], "max_primitives_per_shell": 12,
            "finite_difference_fallback": false, "accuracy_certified": false},
        "electric_dipole": {"result": "x2c.dipole", "convention": qemicore_ints::relativistic::x2c::picture_change::CONVENTION,
            "origin": "centre of nuclear charge", "interpretation": "fixed-decoupling-expectation",
            "field_energy_derivative": false, "two_electron_picture_change": false, "accuracy_certified": false},
        "original_ao_limit": qemicore_scf::x2c::MAX_AOS,
        "primitive_ao_limit": qemicore_ints::relativistic::x2c::MAX_AOS,
        "nuclear_model": "point", "nuclear_models": ["point", "gaussian"],
        "gaussian_nuclei": {"input": "method.nuclei", "radii": "rms_radii_bohr", "units": "Bohr", "ordering": "molecule atom order", "rms_radius_range_bohr": [1e-8, 1e3], "isotope_defaults": false, "nuclear_self_energy": false},
        "two_electron_model": "ordinary-coulomb-exchange",
        "guess": "core", "stability": "off", "second_order": "off",
        "plan_metadata": "x2c", "result_metadata": "x2c",
        "stability_analysis": crate::x2c::stability::capabilities("x2c"),
        "exports": crate::x2c::exports::capabilities(),
        "accuracy_certified": false, "warning_code": crate::x2c::WARNING,
        "uncertainty_omission": crate::x2c::OMISSION,
        "unrestricted_uncertainty_omission": crate::x2c::UHF_OMISSION,
        "spin_diagnostic": "two-component-collinear-determinant/1",
        "unrestricted_diis": "joint-spin",
        "rohf_diagonal_conventions": ["roothaan", "davidson"],
        "rohf_default_convention": crate::x2c::default_rohf_convention(),
        "rohf_spectrum": "x2c.rohf.effective_orbital_energies; convention-dependent, not ionization energies",
        "restricted_open_shell_uncertainty_omission": crate::x2c::ROHF_OMISSION
    })
}

fn automatic_symmetry_capabilities() -> Value {
    serde_json::json!({
            "request": "cell.automatic_symmetry", "result": "cell.automatic_symmetry",
            "method": qemicore_pbc::symmetry::automatic::METHOD,
            "requires": ["workspace_bytes", "policy: all physical bounds and six native stage policies"],
            "scope": "independent element-resolved diagnostic history; original Ewald geometry and ordered charges unchanged",
            "selected_operations": "selected target supplied-primitive basis, explicitly named by geometry hash",
            "unselected": "complete decision and history with warning; no fitted geometry or lower-symmetry fallback",
            "identity_only_selection": "when discovery proposes no larger candidate the identity group is selected with one operation and no warning; an undominated candidate without a witness leaves the decision unselected and is never replaced by the identity",
            "acceptance_scope": "perturbed catalogue under one explicit policy: 142 space-group types (all 139 with at most 12 operations in the first reference setting, plus P4/mmm, I23, Pm-3) and nine types near the bound; larger settings unexercised",
            "planning": "checked report/copy/serialization allowances and separately funded native workspace; no discovery-completion promise",
            "cache": "re-admit current controls and recompute complete diagnostics before reuse",
            "workspace_in_scientific_identity": false,
            "legacy_symmetry_coexistence": "independent diagnostics from the original source, not a composed fitting pipeline",
            "automatic_frame_discovery": true, "accuracy_certified": false,
            "nearest_or_unique_fit": false, "external_resources_required": false,
            "verification_in_progress": false
    })
}

fn periodic_capabilities() -> Value {
    let mut capabilities = serde_json::json!({
        "methods": crate::periodic::METHODS,
        "formats": crate::periodic::FORMATS,
        "requires": ["cell.periodic", "cell.charges_e"],
        "included_point_charge_outputs": ["forces", "stress", "configurational_pressure"],
        "stress_algorithm": qemicore_pbc::ewald::STRESS_ALGORITHM,
        "stress_convention": qemicore_pbc::ewald::STRESS_CONVENTION,
        "stress_cutoff_crossings": "derivative only away from cutoff crossings",
        "symmetry": {
            "request": "cell.symmetry",
            "result": "cell.symmetry",
            "method": crate::periodic::SYMMETRY_METHOD,
            "point_group_method": qemicore_pbc::point_group::METHOD,
            "primitive_method": qemicore_pbc::primitive::METHOD,
            "requires": ["tolerance_bohr", "max_vector_trials", "max_rotation_trials", "max_site_tests"],
            "primitive": "optional separate source-relative primitive cell; source is fitted geometry when fit is enabled, otherwise original input; operations refer to primitive basis when enabled",
            "fit": {
                "request": "cell.symmetry.fit", "result": "cell.symmetry.fit",
                "method": qemicore_pbc::hall::fit::METHOD,
                "requires": ["hall_index", "matching_tolerance_bohr", "validation_tolerance_bohr", "max_principal_strain", "max_site_displacement_bohr", "max_site_tests", "max_permutation_products"],
                "frame": "supplied Hall constraint already in input basis/origin; fit precedes detection; primitive source_crystal_hash names fitted geometry",
                "scope": "separate diagnostic geometry; input cell, Ewald charges/energy/forces/stress unchanged; constraint need not be detected maximal group",
                "automatic_frame_discovery": false, "accuracy_certified": false,
                "external_resources_required": false, "verification_in_progress": false
            },
            "conventional": {
                "request": "cell.symmetry.conventional",
                "result": "cell.symmetry.conventional",
                "method": qemicore_pbc::conventional::crystal::METHOD,
                "basis_method": qemicore_pbc::conventional::METHOD,
                "requires": ["primitive=true", "relative_metric_tolerance", "max_niggli_steps", "max_plane_steps", "site_tolerance_bohr", "max_matching_steps"],
                "operations": "nested conventional operations act on nested conventional sites; parent operations remain primitive",
                "sources": "primitive-site index and centering-coset index per output site; compose with primitive representatives for original input",
                "maximum_volume_index": 4,
                "origin_shift": false,
                "metric_fitting": false,
                "verification_in_progress": false
            },
            "scope": "element-resolved geometry only; not point-charge, spin or electronic symmetry; Ewald cell and charges unchanged",
            "cache": "geometry diagnostics are recomputed and compared before reuse",
            "planning": "conservative requested-search-ceiling and quadratic site workspace; no search-completion guarantee",
            "space_group_assignment": true,
            "space_group": {
                "request": "cell.symmetry.space_group",
                "result": "cell.symmetry.space_group",
                "method": qemicore_pbc::hall::crystal::METHOD,
                "requires": ["primitive=true", "conventional", "origin_tolerance_fractional", "max_origin_candidates", "max_origin_pair_tests", "point_tolerance_fractional", "max_point_pair_tests", "max_projector_tests", "cartesian_tolerance_bohr", "max_validation_steps", "max_site_tests", "max_permutation_products"],
                "preferred_hall_index": "optional; otherwise smallest compatible index in first passing basis",
                "frame": "reference rows=P*conventional rows; reference sites=P*f_conventional-origin; recorded proper signed permutation P; no Ewald geometry/charge change",
                "matches": "all algebraic alternatives in selected basis retained; only selected setting physically validated and labeled",
                "basis_search": "identity first, then lexicographic proper signed-axis permutations; origin work ceilings shared across all attempts",
                "max_basis_trials": qemicore_pbc::hall::crystal::MAX_BASIS_TRIALS,
                "wyckoff": "physical same-element orbit-checked labels, conventional-site order and primitive/coset lineage",
                "universal_basis_search": false,
                "geometry_fitting": false,
                "minimal_parameters": true,
                "parameter_method": qemicore_pbc::wyckoff::parameters::METHOD,
                "parameter_frame": "classified reference representative; offset/24+sum(direction*value); not fitted calculation sites",
                "accuracy_certified": false,
                "external_resources_required": false,
                "verification_in_progress": false
            },
            "standardized_cell": false
        },
        "electronic_engine": true,
        "electronic_engine_scope": "plane-wave Kohn–Sham DFT (periodic.plane_wave) and all-electron Gaussian Bloch HF, DFT and MP2 (periodic.gaussian); the EWALD and PERIODIC-BADER methods listed here run no electronic structure",
        "uncertainty_omission": crate::periodic::UNCERTAINTY_OMISSION,
        "uncertainty_omission_applies_to": "Ewald sums without an energy truncation bound: every 2d_vacuum and 1d_vacuum sum, and a 3d_tin_foil sum whose bound is refused; see ewald_boundaries.supported[].truncation_bound"
    });
    capabilities["automatic_symmetry"] = automatic_symmetry_capabilities();
    capabilities["ewald_requires"] =
        serde_json::json!(["cell.ewald", "method.basis=none", "task.prop=energy"]);
    capabilities["ewald_boundaries"] = ewald_boundary_capabilities();
    capabilities["properties"] = serde_json::json!(["energy", "charges"]);
    capabilities["plane_wave"] = crate::periodic::plane_wave::capabilities();
    capabilities["gaussian"] = crate::periodic::gaussian::capabilities();
    capabilities["bader"] = periodic_bader_capabilities();
    capabilities["kmesh"] = crate::periodic::kmesh_capabilities();
    capabilities["pseudopotentials"] = pseudopotential_capabilities();
    capabilities
}

// The bundled pseudopotential registry, read from the same embedded manifest
// the library loader verifies each potential against. Listing a potential is
// not a claim that any calculation uses it: no job field selects one. A
// manifest that does not parse leaves every hash null rather than inventing one.
fn pseudopotential_capabilities() -> Value {
    use qemicore_pbc::pseudo::{self, library};
    let manifest: Value = serde_json::from_str(library::MANIFEST).unwrap_or(Value::Null);
    let elements: Vec<Value> = library::SYMBOLS
        .iter()
        .map(|symbol| {
            let entry = &manifest["elements"][symbol];
            json!({
                "symbol": symbol,
                "recorded_hash": entry["recorded_hash"],
                "source_hash": entry["provenance"]["source_hash"],
                "license": entry["provenance"]["license"]
            })
        })
        .collect();
    let mut licenses: Vec<&str> = elements
        .iter()
        .filter_map(|element| element["license"].as_str())
        .collect();
    licenses.sort_unstable();
    licenses.dedup();
    json!({
        "format": pseudo::SCHEMA,
        "manifest_schema": manifest["schema"],
        "collection": library::COLLECTION,
        "symbols": library::SYMBOLS,
        "licenses": licenses,
        "license_text_embedded": !library::LICENSE.is_empty(),
        "attribution_notice_embedded": !library::NOTICE.is_empty(),
        "elements": elements,
        "recorded_hash": "canonical BLAKE3 identity of the native payload under the format schema; detects change, not authenticity or physical accuracy",
        "source_hash": "BLAKE3 of the exact uncompressed upstream UPF bytes",
        "consumed_by": "the plane-wave engine (qemicore_pw::species::Species::bundled, through qemicore_pbc::pseudo::library::load); the opt-in semicore and refitted-model-core sets through cell.plane_wave.pseudopotentials",
        "job_request": "method.method = \"PW-DFT\" on a [cell] job",
        "electronic_engine": true,
        "native_physical_validation": false,
        "external_resources_required": false
    })
}

// One entry per boundary the native sum implements, selected by `cell.periodic`
// alone. The top-level stress fields above describe the bulk boundary only.
fn ewald_boundary_capabilities() -> Value {
    use qemicore_pbc::ewald::Boundary;
    serde_json::json!({
        "selected_by": "number of true entries in cell.periodic; never inferred from vacuum or geometry",
        "supported": [
            {
                "boundary": Boundary::Bulk.as_str(), "schema": Boundary::Bulk.schema(),
                "periodic_axes": 3,
                "charge_policies": ["require_neutral", "uniform_background"],
                "outputs": ["energy", "forces", "stress", "configurational_pressure"],
                "truncation_bound": {
                    "method": qemicore_pbc::ewald::BOUND_METHOD,
                    "result": "cell.ewald_truncation_bound",
                    "in_native_document": false,
                    "quantity": "magnitude of the energy omitted by the real and reciprocal cutoffs, in exact arithmetic at the given screening length",
                    "budget_term": {"kind": "numeric", "basis": "bound", "source": crate::periodic::TRUNCATION_BOUND_SOURCE},
                    "covers": ["energy"],
                    "excludes": ["floating-point error", "forces", "stress", "electronic structure"],
                    "rigorous": true,
                    "tight": false,
                    "looseness": "sum of charge magnitudes in place of structure factors and a whole-cell integral comparison; grows with the cell diagonal relative to the screening length",
                    "refused_for": "cells whose conditioning, or whose real cutoff relative to the cell size, leaves the cutoff classification of lattice points unresolved to a 1e-6 radius margin, and unrepresentable bounds; the result then carries no bound and the unbounded omission, and its EWALD_UNCERTAINTY_UNESTIMATED warning message ends with the refusal and its reason",
                    "uncertainty_omission": crate::periodic::BOUNDED_UNCERTAINTY_OMISSION,
                    "budget_total": "unavailable: the budget stays incomplete",
                    "cache": "recomputed from cell, charges and controls and compared before reuse; stored results without it are recomputed"
                }
            },
            {
                "boundary": Boundary::Slab.as_str(), "schema": Boundary::Slab.schema(),
                "periodic_axes": 2,
                "charge_policies": ["require_neutral"],
                "outputs": ["energy", "forces"],
                "stress": false,
                // The bulk derivation does not carry over, so a slab result has
                // no bound, no budget term and the unbounded omission.
                "truncation_bound": false,
                "uncertainty_omission": crate::periodic::UNCERTAINTY_OMISSION,
                "reciprocal_lattice": "two-dimensional reciprocal lattice of the two periodic vectors; the third lattice vector only locates sites and is never wrapped",
                "reciprocal_work": "reciprocal-box vectors times unordered site pairs, charged to max_reciprocal_trials"
            },
            {
                "boundary": Boundary::Wire.as_str(), "schema": Boundary::Wire.schema(),
                "periodic_axes": 1,
                "charge_policies": ["require_neutral"],
                "outputs": ["energy", "forces"],
                "stress": false,
                // No bound is derived for the wire sum either: no budget term
                // and the unbounded omission.
                "truncation_bound": false,
                "uncertainty_omission": crate::periodic::UNCERTAINTY_OMISSION,
                "reciprocal_lattice": "wavevectors 2 pi m / period of the one periodic vector; the other two lattice vectors only locate sites and are never wrapped",
                "reciprocal_work": "reciprocal-box wavevectors times unordered site pairs, charged to max_reciprocal_trials; each pair term integrates the kernel numerically",
                "reciprocal_kernel": {
                    "function": "K(x, y) = int_1^inf exp(-x t - y/t) dt/t at x = (k * screening_length / 2)^2 and y = (distance across the axis / screening_length)^2",
                    "evaluation": "16-point Gauss-Legendre panels in ln t; at most 40 panels per value over the tested argument range, refused above 256",
                    "argument_min": qemicore_pbc::ewald::WIRE_KERNEL_ARGUMENT_MIN,
                    "argument_max": qemicore_pbc::ewald::WIRE_KERNEL_ARGUMENT_MAX,
                    "applies_to": "x of every wavevector k inside the reciprocal cutoff; y is unrestricted: measured up to 1.2e17, above which every value in the x range is an exact zero",
                    "below_range": "INVALID_INPUT ewald.lengths: screening length under about 3.2e-7 of the period; decided before the image bounds",
                    "above_range": "INVALID_INPUT ewald.controls: lower the reciprocal cutoff; the refused terms are below 1e-304; decided before the image bounds, which refuse instead (UNSUPPORTED) where the range ends beyond wavevector one million",
                    "accuracy_certified": false
                }
            }
        ],
        "refused": "zero periodic axes (isolated)",
        // The method-level output and stress entries beside this block predate
        // the slab boundary and describe the bulk boundary only.
        "top_level_outputs_describe": Boundary::Bulk.as_str(),
        "top_level_output_keys": ["included_point_charge_outputs", "stress_algorithm", "stress_convention", "stress_cutoff_crossings"],
        "geometry_diagnostics": {
            "requests": ["cell.symmetry", "cell.automatic_symmetry"],
            "boundaries": [Boundary::Bulk.as_str()],
            "refusal": crate::periodic::DIAGNOSTICS_NEED_BULK,
            "refused_at": "job resolution, identically by plan, run and cache lookup, before any search"
        }
    })
}

fn periodic_bader_capabilities() -> Value {
    serde_json::json!({
        "method": crate::periodic::density::METHOD,
        "request": "method.method=PERIODIC-BADER; method.basis=plane-waves; task.prop=charges; cell.bader",
        "result": "cell.bader", "max_functions": crate::periodic::density::MAX_FUNCTIONS,
        "max_basins": crate::periodic::density::MAX_BASINS,
        "max_points": qemicore_props::bader::MAX_POINTS,
        "density": "explicit total or alpha/beta exactly Hermitian complex column-major matrices and complete native mode order",
        "cell": "fully periodic native Bravais cell; positive Cartesian-diagonal input retains legacy arithmetic; no metric snapping",
        "bravais": {
            "method": crate::periodic::density::BRAVAIS_METHOD,
            "geometry": qemicore_pbc::voronoi::METHOD,
            "partition": qemicore_props::bader::BRAVAIS_METHOD,
            "association": qemicore_props::bader::association::BRAVAIS_METHOD,
            "convergence": qemicore_props::bader::periodic::convergence::BRAVAIS_METHOD,
            "retained_geometry_bytes": qemicore_props::bader::BRAVAIS_RETAINED_BYTES,
            "max_faces": qemicore_pbc::voronoi::MAX_FACES,
            "geometry_certified": false
        },
        "reference_charges": "explicit nonnegative cell.charges_e; all-electron or valence-only assertion",
        "energy_computed": false, "scf_computed": false, "external_resources_required": false,
        "convergence": {
            "request": "cell.bader.convergence (optional; all controls explicit)",
            "result": "cell.bader.convergence; main populations describe final unshifted fine grid",
            "method": qemicore_props::bader::periodic::convergence::METHOD,
            "max_rounds": qemicore_props::bader::periodic::convergence::MAX_ROUNDS,
            "samples_per_round": 16,
            "expected_counts": "total and alpha-minus-beta traces of the checked orthonormal plane-wave density",
            "certificate": "measured fixed-cell spacing/phase stability only; not SCF or physical accuracy"
        },
        "cache": "full native recomputation before bounded lookup, exact result comparison and preserved audit mismatches",
        "model": crate::periodic::density::MODEL
    })
}

fn resp_capabilities() -> Value {
    serde_json::json!({
        "request": "task.charges = resp-two-stage; exactly one of task.resp, task.resp_topology, task.resp_import or task.resp_ensemble.variables", "result": "props.resp",
        "method": qemicore_props::esp::resp::METHOD,
        "maximum_atoms": qemicore_props::esp::resp::MAX_ATOMS,
        "stage_one_strength": qemicore_props::esp::resp::STAGE_ONE_STRENGTH,
        "stage_two_strength": qemicore_props::esp::resp::STAGE_TWO_STRENGTH,
        "width": qemicore_props::esp::resp::WIDTH,
        "atom_indices": "zero-based", "density": "scf-spin-summed",
        "chemical_equivalence": "explicit caller assertions or exact labelled-bond graph automorphism orbits",
        "topological_assignment": true,
        "ensemble": {
            "request": "task.resp_ensemble", "result": "props.resp.ensemble",
            "method": qemicore_props::esp::resp::ensemble::METHOD,
            "maximum_conformers": qemicore_props::esp::resp::ensemble::MAX_CONFORMERS,
            "maximum_points": qemicore_props::esp::resp::ensemble::MAX_POINTS,
            "maximum_additional_geometry_bytes": crate::resp::ensemble::MAX_INPUT_BYTES,
            "primary_conformer_index": 0, "weights": "positive relative; normalized to sum one for fitting",
            "shared_charges": "all atoms in both stages", "automatic_atom_mapping": false,
            "shared_charges_require_variables_omitted": true,
            "mapped_variables": mapped_resp_capabilities(),
            "conformer_generation": false, "geometry_changing_jobs": false,
            "external_resources_required": false
        },
        "topology_import": {
            "request": "task.resp_import",
            "formats": ["sdf", "mol", "mol2"],
            "molfile_versions": ["V2000", "V3000"],
            "maximum_input_bytes": qemicore_mol::io::topology::MAX_INPUT_BYTES,
            "maximum_input_lines": qemicore_mol::io::topology::MAX_INPUT_LINES,
            "maximum_line_bytes": qemicore_mol::io::topology::MAX_LINE_BYTES,
            "canonicalizes_to": "task.resp_topology",
            "mol2_partial_charges_are_formal": false,
            "v3000": {
                "elements": "H-Rn", "isotope_label_elements": "H-Ar", "maximum_atoms": qemicore_mol::topology::MAX_ATOMS,
                "maximum_logical_record_bytes": qemicore_mol::io::topology::MAX_LINE_BYTES,
                "bond_orders": [1, 2, 3, 4], "atom_order": "input record order; identifiers remapped",
                "labels": "integer CHG and MASS; caller arrays are assertions",
                "isotope_labels_set_dynamics_masses": false,
                "coordinate_bond_perception": false, "external_resources_required": false,
                "verification_in_progress": false
            },
            "unsupported": ["legacy-only SDF atom charge codes", "stereochemical annotations", "query bonds", "unrepresented chemical properties"]
        },
        "topological_method": "topological-two-stage-resp/1",
        "topology_labels": "explicit zero-based bonds (orders 1..4), formal charges and isotopes; no stereochemistry",
        "topology_search_nodes": {"default": 1_000_000, "minimum": 1, "maximum": 10_000_000},
        "no_methyl_methylene": "stage two skipped; retain stage-one charges; omit stage-two conditioning",
        "automatic_connectivity": false, "external_resources_required": false,
        "amber_compatibility_certified": false, "warning_codes": ["RESP_UNAVAILABLE"]
    })
}

pub(crate) fn mapped_resp_capabilities() -> Value {
    serde_json::json!({
        "request": "task.resp_ensemble.variables",
        "method": qemicore_props::esp::resp::ensemble::mapped::METHOD,
        "result": "props.resp", "result_status": "computed_mapped",
        "required_controls": ["stage_one_equivalences", "stage_two_free", "stage_two_equivalences"],
        "exclusive_with": ["task.resp", "task.resp_topology", "task.resp_import"],
        "site_indices": "zero-based conformer and atom; primary conformer is zero",
        "charge_layout": "conformer-major then input atom order",
        "maximum_variables_per_stage": qemicore_props::esp::resp::ensemble::mapped::MAX_VARIABLES,
        "maximum_conformers": qemicore_props::esp::resp::ensemble::MAX_CONFORMERS,
        "maximum_atoms_per_conformer": qemicore_props::esp::resp::MAX_ATOMS,
        "maximum_points": qemicore_props::esp::resp::ensemble::MAX_POINTS,
        "charge_constraints": "one per conformer; compatible redundant rows reduced",
        "stage_two": "explicit selected sites; others retain their own stage-one bits",
        "stage_two_inherits_stage_one_equivalences": false,
        "weights": "normalized positive conformer weights on residual sums and heavy-atom restraints",
        "per_sample_count_normalization": false,
        "ordinary_cache_validation": "bounded metadata, constraints, provenance and residual consistency; not full electronic replay",
        "ordinary_cache_maximum_payload_bytes": crate::resp::mapped::CACHE_PAYLOAD_BYTES,
        "retained_cache_validation": "complete-native-ensemble-replay",
        "automatic_atom_mapping": false, "conformer_generation": false,
        "geometry_changing_jobs": false, "physical_accuracy_certified": false,
        "external_resources_required": false, "verification_in_progress": false
    })
}

fn multipole_capabilities() -> Value {
    serde_json::json!({
        "request": "task.multipoles", "result": "props.multipoles",
        "ranks": {"minimum": 1, "maximum": qemicore_ints::MAX_CARTESIAN_MOMENT_RANK, "required": true},
        "origin": "origin_bohr, or centre of nuclear charge at the evaluated geometry when omitted",
        "density": crate::multipoles::DENSITY,
        "convention": qemicore_props::multipole::CONVENTION,
        "unit": "e*bohr^rank", "correlated_density": false,
        "external_resources_required": false, "accuracy_certified": false,
        "warning_codes": ["MULTIPOLES_UNAVAILABLE"]
    })
}

fn becke_capabilities() -> Value {
    serde_json::json!({
        "request": "task.charges = becke", "grid": "task.charge_grid (independent of engine.grid)",
        "result": "props.becke", "method": crate::becke::METHOD,
        "spin": "alpha-minus-beta partition when available", "renormalized": false,
        "per_atom_accuracy_certified": false, "external_atomic_data_required": false,
        "warning_codes": ["BECKE_UNAVAILABLE"]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_path_capability_records_verified_rhf_without_broader_counting_claims() {
        let document = capabilities_document().unwrap();
        let scans = &document["hindered_rotors"]["fresh_scan_jobs"];
        let relaxed = &scans["relaxation"];
        assert_eq!(relaxed["explicit_modes_and_divisors_required"], false);
        assert_eq!(
            relaxed["explicit_modes_required_without_model_path_matching"],
            true
        );
        assert_eq!(relaxed["explicit_divisors_required"], true);
        assert_eq!(relaxed["rigid_mode_matching"], false);
        assert_eq!(relaxed["rigid_joint_counting"], false);
        // The earlier explicit-mode relaxation and rigid matching checkpoints stand.
        assert_eq!(relaxed["verification_in_progress"], false);
        let matching = &scans["mode_matching"];
        assert_eq!(matching["default_tangent_source"], "rigid-fragment");
        assert_eq!(
            matching["method"],
            crate::rotor_jobs::scans::matching::METHOD
        );
        assert_eq!(matching["verification_in_progress"], false);
        let paths = &matching["model_path"];
        assert_eq!(
            paths["request"],
            "engine.thermo.rotor_matching.tangent_source"
        );
        assert_eq!(paths["value"], "model-path");
        assert_eq!(
            paths["method"],
            crate::rotor_jobs::scans::matching::PATH_METHOD
        );
        assert_eq!(
            paths["model_note"],
            crate::rotor_jobs::scans::matching::PATH_NOTE
        );
        assert_eq!(paths["sources"], json!(["rigid", "relaxed"]));
        assert_eq!(paths["max_rigid_atoms"], 128);
        assert_eq!(paths["max_relaxed_atoms"], 32);
        for flag in [
            "fresh_primary_derivatives_required_for_relaxed_sources",
            "primary_energy_and_complete_modes_checked",
            "source_evidence_retained",
            "full_fresh_cache_replay",
        ] {
            assert_eq!(paths[flag], true, "{flag}");
        }
        for flag in [
            "relaxed_joint_counting",
            "global_branch_proof",
            "chemical_candidate_discovery",
            "physical_accuracy_certified",
            "external_resources_required",
            "verification_in_progress",
        ] {
            assert_eq!(paths[flag], false, "{flag}");
        }
        assert_eq!(paths["end_to_end_tested_references"], json!(["RHF"]));
    }

    #[test]
    fn isotope_thermo_capability_keeps_counting_and_physical_limits_explicit() {
        let caps = capabilities_document().unwrap();
        let t = &caps["isotope_thermochemistry"];
        assert_eq!(t["request"], "engine.isotope_spectrum.thermo");
        assert_eq!(t["result"], "freq_analytic.isotope_thermo");
        assert_eq!(t["method"], crate::isotope_spectrum::thermo::METHOD);
        assert_eq!(
            t["native_method"],
            qemicore_opt::isotope_spectra::thermo::METHOD
        );
        for key in [
            "complete_species_stabilizers",
            "all_raw_component_corrections",
            "local_hessian_and_continuous_kernel_checks",
            "full_fresh_cache_replay",
            "ordinary_cache_memory_planned",
            "full_audit_additional_memory",
            "primary_thermochemistry_unchanged",
        ] {
            assert_eq!(t[key], true, "{key}");
        }
        for key in [
            "spin_weights",
            "isotope_exchange_equilibrium",
            "physical_accuracy_certified",
            "external_resources_required",
        ] {
            assert_eq!(t[key], false, "{key}");
        }
        assert_eq!(t["additional_scf_evaluations"], 0);
        assert_eq!(t["required_controls"].as_array().unwrap().len(), 11);
        assert_eq!(
            t["end_to_end_tested_references"],
            json!(["RHF", "UHF", "ROHF", "RKS", "UKS"])
        );
        assert_eq!(
            t["standalone_worker_cache_audit_tested_references"],
            json!(["RHF"])
        );
        assert_eq!(t["verification_in_progress"], false);
    }

    #[test]
    fn isotope_raman_capability_keeps_displaced_scf_and_physical_limits_explicit() {
        let caps = capabilities_document().unwrap();
        let r = &caps["isotope_raman"];
        assert_eq!(r["request"], "engine.isotope_spectrum.raman");
        assert_eq!(r["result"], "freq_analytic.isotope_raman");
        assert_eq!(r["method"], crate::isotope_spectrum::raman::METHOD);
        assert_eq!(
            r["native_method"],
            qemicore_opt::isotope_spectra::raman::METHOD
        );
        assert_eq!(
            r["end_to_end_tested_references"],
            json!(["RHF", "UHF", "ROHF", "RKS", "UKS"])
        );
        assert_eq!(
            r["standalone_worker_cache_audit_tested_references"],
            json!(["RHF"])
        );
        for field in [
            "external_resources_required",
            "verification_in_progress",
            "mixture_thermochemistry",
            "physical_accuracy_certified",
            "spin_weights",
            "analytic_nuclear_polarizability_derivative",
        ] {
            assert_eq!(r[field], false, "{field}");
        }
        for field in [
            "raw_displaced_response_evidence",
            "full_fresh_cache_replay",
            "ordinary_cache_memory_planned",
            "full_audit_additional_memory",
        ] {
            assert_eq!(r[field], true, "{field}");
        }
    }

    #[test]
    fn isotope_spectrum_capability_preserves_ir_only_source_and_verification_scope() {
        let caps = capabilities_document().unwrap();
        let spectrum = &caps["isotope_spectrum"];
        assert_eq!(spectrum["request"], "engine.isotope_spectrum");
        assert_eq!(spectrum["method"], crate::isotope_spectrum::METHOD);
        assert_eq!(spectrum["mass_dataset"], qemicore_mol::isotope::DATASET);
        assert_eq!(
            spectrum["abundance_dataset"],
            qemicore_mol::isotope::abundance::DATASET
        );
        assert_eq!(
            spectrum["normalization"],
            qemicore_mol::isotope::mixture::NORMALIZATION
        );
        assert_eq!(
            spectrum["end_to_end_tested_references"],
            json!(["RHF", "UHF", "ROHF", "RKS", "UKS"])
        );
        assert_eq!(
            spectrum["standalone_worker_cache_audit_tested_references"],
            json!(["RHF"])
        );
        for field in [
            "raman",
            "mixture_thermochemistry",
            "spin_weights",
            "uncertainty_propagation",
            "physical_accuracy_certified",
            "external_resources_required",
            "verification_in_progress",
        ] {
            assert_eq!(spectrum[field], false, "{field}");
        }
        assert_eq!(spectrum["full_fresh_cache_replay"], true);
        assert_eq!(spectrum["additional_scf_evaluations"], 0);
        assert_eq!(caps["named_isotopes"]["natural_abundances"], false);
    }

    #[test]
    fn mapped_resp_capability_keeps_explicit_sites_result_shape_and_cache_scope() {
        let document = capabilities_document().unwrap();
        let ensemble = &document["resp"]["ensemble"];
        assert_eq!(ensemble["shared_charges_require_variables_omitted"], true);
        let mapped = &ensemble["mapped_variables"];
        assert_eq!(mapped["request"], "task.resp_ensemble.variables");
        assert_eq!(
            mapped["method"],
            qemicore_props::esp::resp::ensemble::mapped::METHOD
        );
        assert_eq!(mapped["result_status"], "computed_mapped");
        assert_eq!(mapped["maximum_variables_per_stage"], 512);
        assert_eq!(mapped["maximum_conformers"], 64);
        assert_eq!(mapped["maximum_atoms_per_conformer"], 256);
        assert_eq!(mapped["ordinary_cache_maximum_payload_bytes"], 4 << 20);
        assert_eq!(
            mapped["retained_cache_validation"],
            "complete-native-ensemble-replay"
        );
        assert_eq!(
            mapped["required_controls"],
            json!([
                "stage_one_equivalences",
                "stage_two_free",
                "stage_two_equivalences"
            ])
        );
        for flag in [
            "stage_two_inherits_stage_one_equivalences",
            "per_sample_count_normalization",
            "automatic_atom_mapping",
            "conformer_generation",
            "geometry_changing_jobs",
            "physical_accuracy_certified",
            "external_resources_required",
            "verification_in_progress",
        ] {
            assert_eq!(mapped[flag], false, "{flag}");
        }
        assert_eq!(
            mapped,
            &document["retained_interaction"]["reference_resp_mapped"]
        );
    }

    #[test]
    fn retained_localization_capability_keeps_actual_occupied_reference_scope() {
        let document = capabilities_document().expect("document");
        let local = &document["retained_interaction"]["reference_localization"];
        assert_eq!(local["request"], "task.localize");
        assert_eq!(local["result"], "props.localized");
        assert_eq!(local["schemes"], json!(["boys", "pipek-mezey"]));
        assert_eq!(local["methods"], json!(["HF", "RHF", "MP2"]));
        assert_eq!(
            local["frame"],
            "actual full occupied restricted SCF reference"
        );
        assert_eq!(
            local["starting_frame_hash"],
            "factorization.interaction.properties.occupied_orbitals_hash"
        );
        assert_eq!(local["open_shell"], false);
        assert_eq!(local["additional_scf"], false);
        assert_eq!(local["correlated_or_active_only_orbitals"], false);
        assert_eq!(
            local["self_consistent_corruption_requires_native_audit"],
            true
        );
        assert_eq!(local["global_optimum_certified"], false);
        assert_eq!(local["physical_accuracy_certified"], false);
        assert_eq!(local["external_resources_required"], false);
        assert_eq!(local["verification_in_progress"], false);
        assert_eq!(
            document["retained_interaction"]["verification_in_progress"],
            false
        );
    }

    #[test]
    fn retained_stockholder_capability_distinguishes_atomic_and_molecular_references() {
        let document = capabilities_document().expect("document");
        let stockholder = &document["retained_interaction"]["reference_stockholder"];
        assert_eq!(stockholder["request"], "task.charges");
        assert_eq!(stockholder["result"], "props.hirshfeld");
        assert_eq!(stockholder["schemes"], json!(["hirshfeld", "cm5"]));
        assert_eq!(stockholder["cm5"], true);
        assert_eq!(
            stockholder["cm5_correction"],
            json!({
                "convention": "retained-native-cm5/1", "elements": "H-Ar",
                "raw_result": "props.hirshfeld.charges",
                "corrected_result": "props.hirshfeld.cm5",
                "additional_atomic_scf": false, "additional_molecular_scf": false,
                "cm5m": false, "parameter_provenance": "data/cm5",
            })
        );
        assert_eq!(
            stockholder["methods"],
            json!(["HF", "RHF", "UHF", "ROHF", "MP2"])
        );
        assert_eq!(
            stockholder["density"],
            "full retained SCF reference; alpha plus beta for open shells"
        );
        assert_eq!(
            stockholder["atomic_references"],
            "native fractional-occupation neutral atoms"
        );
        assert_eq!(
            stockholder["atomic_reference_reuse"],
            "per element per partition"
        );
        assert_eq!(stockholder["additional_molecular_scf"], false);
        assert_eq!(stockholder["additional_atomic_scf"], true);
        assert_eq!(stockholder["grid"], "ordinary non-DFT default");
        assert_eq!(
            stockholder["self_consistent_corruption_requires_native_audit"],
            true
        );
        for field in [
            "independent_grid",
            "renormalized",
            "hirshfeld_i",
            "physical_accuracy_certified",
            "external_resources_required",
            "verification_in_progress",
        ] {
            assert_eq!(stockholder[field], false, "{field}");
        }
        assert_eq!(
            document["retained_interaction"]["reference_partitions"]["additional_scf"],
            false
        );
        assert_eq!(
            document["retained_interaction"]["verification_in_progress"],
            false
        );
    }

    /// The orbital-cube spellings are published per reference, and every
    /// published field name is one the request parser accepts.
    #[test]
    fn retained_export_capability_names_one_orbital_cube_spelling_per_reference() {
        let document = capabilities_document().expect("document");
        let exports = &document["retained_interaction"]["reference_exports"];
        assert_eq!(
            exports["cube_fields"],
            json!([
                "density",
                "spin-density",
                "esp",
                "homo",
                "lumo",
                "mo:N",
                "alpha-homo",
                "alpha-lumo",
                "beta-homo",
                "beta-lumo",
                "alpha:N",
                "beta:N"
            ])
        );
        // Every published field name is one the request parser accepts.
        for name in exports["cube_fields"].as_array().expect("fields") {
            let name = name.as_str().expect("name").replace('N', "3");
            assert!(crate::cubes::Field::parse(&name).is_ok(), "{name}");
        }
        assert_eq!(
            exports["orbital_cube_reference"],
            "RHF, UHF and ROHF, each by its own spelling; no default spin"
        );
        assert_eq!(
            exports["orbital_cube_spellings"],
            json!({
                "RHF": "homo, lumo, mo:N; the one doubly occupied set",
                "UHF": "alpha-homo, alpha-lumo, beta-homo, beta-lumo, alpha:N, beta:N; each spin's own set",
                "ROHF": "mo:N on the one shared spatial set; alpha-homo, alpha-lumo, beta-homo, beta-lumo by occupation; energies, and the mixing of orbitals within the doubly occupied and virtual blocks, from the selected native ROHF convention"
            })
        );
        assert_eq!(
            exports["orbital_cube_refusals"],
            "before any SCF: a spelling of another reference, a HOMO of a spin with no electrons, a LUMO of a spin whose electrons fill the basis, an index of zero or past the basis"
        );
        assert_eq!(exports["open_shell_orbital_cubes"], true);
    }

    #[test]
    fn retained_export_capability_keeps_full_reference_ownership_and_cache_scope() {
        let document = capabilities_document().expect("document");
        let exports = &document["retained_interaction"]["reference_exports"];
        assert_eq!(exports["requests"], json!(["task.cubes", "task.molden"]));
        assert_eq!(exports["result"], "separate workflow artifacts");
        assert_eq!(
            exports["methods"],
            json!(["HF", "RHF", "UHF", "ROHF", "MP2"])
        );
        assert_eq!(
            exports["properties"],
            json!([
                "energy",
                "resource",
                "polarizability",
                "gradient",
                "optimize",
                "frequencies"
            ])
        );
        assert_eq!(exports["orbital_indexing"], "one-based");
        assert_eq!(
            exports["density"],
            "full retained SCF reference; alpha plus beta for open shells"
        );
        assert_eq!(
            exports["orbital_frame"],
            "full canonical SCF reference, not localized or active-space orbitals"
        );
        assert_eq!(
            exports["molden_spin_sets"],
            json!({
                "RHF": "Alpha; occupations 2/0",
                "UHF": "Alpha and Beta; occupations 1/0 per spin",
                "ROHF": "Alpha spatial set; occupations 2/1/0; selected native ROHF energies"
            })
        );
        assert_eq!(exports["max_cube_fields"], 132);
        assert_eq!(
            exports["molden_restrictions"],
            "angular momentum through g; one pure/Cartesian convention per d/f/g angular momentum"
        );
        assert_eq!(exports["max_field_name_bytes"], 32);
        assert_eq!(exports["max_grid_points"], 20_000_000);
        assert_eq!(
            exports["grid_spacing_bohr"],
            qemicore_props::cube::DEFAULT_SPACING
        );
        assert_eq!(
            exports["grid_padding_bohr"],
            qemicore_props::cube::DEFAULT_PADDING
        );
        assert_eq!(exports["fixed_output_owners"], 1);
        assert_eq!(
            exports["automatic_family"],
            json!({
                "properties": ["resource"], "artifacts": "actual selected candidate",
                "retained_output_owners": 2
            })
        );
        assert_eq!(exports["cache"], "bypass");
        assert_eq!(
            exports["memory"],
            "parent-funded logical quota through workflow handoff; returned artifacts caller-owned"
        );
        for field in [
            "cache_audit",
            "additional_scf",
            "correlated_density",
            "failure_partial_payload",
            "physical_accuracy_certified",
            "external_resources_required",
        ] {
            assert_eq!(exports[field], false, "{field}");
        }
        assert_eq!(exports["verification_in_progress"], false);
        assert_eq!(
            document["retained_interaction"]["verification_in_progress"],
            false
        );
    }

    /// The paired ECP and X2C export scopes: which jobs, which fields, what is
    /// refused and the request bounds, pinned so that none can change quietly.
    #[test]
    fn ecp_and_x2c_export_capabilities_pin_their_scope_and_refusals() {
        let document = capabilities_document().expect("document");
        let fields = json!([
            "density",
            "spin-density",
            "homo",
            "lumo",
            "mo:N",
            "alpha-homo",
            "alpha-lumo",
            "beta-homo",
            "beta-lumo",
            "alpha:N",
            "beta:N"
        ]);
        for (route, methods) in [
            (
                "ecp",
                json!(["ECP-RHF", "ECP-UHF", "ECP-ROHF", "ECP-RKS", "ECP-UKS"]),
            ),
            (
                "x2c",
                json!(["X2C-RHF", "X2C-UHF", "X2C-ROHF", "X2C-RKS", "X2C-UKS"]),
            ),
        ] {
            let exports = &document[route]["exports"];
            assert_eq!(exports["requests"], json!(["task.cubes", "task.molden"]));
            assert_eq!(exports["methods"], methods, "{route}");
            assert_eq!(
                exports["properties"],
                json!(["energy", "dipole", "quadrupole"])
            );
            // No electrostatic potential is published, and every published
            // field name is one the request parser accepts.
            assert_eq!(exports["cube_fields"], fields, "{route}");
            for name in exports["cube_fields"].as_array().expect("fields") {
                let name = name.as_str().expect("name").replace('N', "3");
                assert!(crate::cubes::Field::parse(&name).is_ok(), "{name}");
            }
            assert_eq!(exports["esp"], false, "{route}");
            assert!(exports["esp_refusal"].is_string(), "{route}");
            assert_eq!(exports["cache"], "bypass");
            assert_eq!(exports["max_cube_fields"], 132);
            assert_eq!(exports["max_field_name_bytes"], 32);
            for field in [
                "cache_audit",
                "additional_scf",
                "failure_partial_payload",
                "physical_accuracy_certified",
                "external_resources_required",
            ] {
                assert_eq!(exports[field], false, "{route}.{field}");
            }
            let unsupported = exports["unsupported"].as_array().expect("unsupported");
            for refused in [
                "esp cubes",
                "exports on gradient, optimize, frequencies and resource jobs",
                "fchk and other wavefunction-file formats",
            ] {
                assert!(unsupported.contains(&json!(refused)), "{route}: {refused}");
            }
        }
        // What each route's density is, and what it is not.
        let ecp = &document["ecp"]["exports"];
        assert_eq!(ecp["core_density_reconstruction"], false);
        assert!(
            ecp["density"]
                .as_str()
                .expect("text")
                .starts_with("valence pseudo-density")
        );
        assert!(
            ecp["cube_atom_records"]
                .as_str()
                .expect("text")
                .contains("effective ion charge")
        );
        assert!(ecp["no_replaced_core"].is_string());
        let x2c = &document["x2c"]["exports"];
        assert_eq!(x2c["untransformed_density"], false);
        assert_eq!(x2c["density_convention"], "sf-x2c-rkb-scalar-density/1");
        assert_eq!(x2c["two_electron_picture_change"], false);
        assert!(
            x2c["unsupported"]
                .as_array()
                .expect("unsupported")
                .contains(&json!("untransformed-density cubes"))
        );
        // The paired route no longer lists exports as wholly unsupported; it
        // lists what of them still is.
        let unsupported = document["ecp"]["unsupported"]
            .as_array()
            .expect("unsupported");
        assert!(!unsupported.contains(&json!("exports")));
        assert!(unsupported.contains(&json!(
            "esp cubes, fchk and exports outside energy/dipole/quadrupole jobs"
        )));
    }

    #[test]
    fn retained_static_response_capability_names_native_reference_and_exclusions() {
        let document = capabilities_document().expect("document");
        let response = &document["retained_interaction"]["static_response"];
        assert_eq!(response["kinds"], json!(["spectral", "thc"]));
        assert_eq!(response["methods"], json!(["HF", "RHF", "UHF", "ROHF"]));
        assert_eq!(response["result"], "polarizability");
        assert_eq!(
            response["provenance"],
            "factorization.interaction.properties.response"
        );
        assert_eq!(response["same_interaction"], true);
        assert_eq!(response["reference_exports"], true);
        for flag in [
            "additional_scf",
            "finite_frequency",
            "correlated_response",
            "nuclear_derivatives",
            "automatic_family",
            "resp_ensemble",
            "physical_accuracy_certified",
            "external_resources_required",
        ] {
            assert_eq!(response[flag], false, "{flag}");
        }
        assert_eq!(response["verification_in_progress"], false);
    }

    #[test]
    fn retained_nuclear_gradient_capability_names_complete_energy_and_replay_scope() {
        let document = capabilities_document().unwrap();
        let g = &document["retained_interaction"]["nuclear_gradient"];
        assert_eq!(g["method"], "finite-difference");
        assert_eq!(g["default_step_bohr"], 0.001);
        assert_eq!(g["provenance"], "gradient.retained");
        assert_eq!(g["methods"], json!(["HF", "RHF", "UHF", "ROHF", "MP2"]));
        assert_eq!(
            g["cache_validation"],
            "complete-native-primary-and-stencil-replay"
        );
        assert_eq!(g["cache_payload_limit_bytes"], 16 << 20);
        assert_eq!(g["primary_properties_and_exports"], true);
        assert_eq!(g["no_export_plan_includes_cache_workspace"], true);
        assert_eq!(g["verification_in_progress"], false);
        assert_eq!(g["optimization_or_hessian"], true);
        assert_eq!(g["optimization"], true);
        assert_eq!(g["hessian"], true);
        for name in [
            "analytic",
            "automatic_family",
            "resp_ensemble",
            "retained_dft",
            "branch_continuity_certified",
            "physical_accuracy_certified",
            "external_resources_required",
        ] {
            assert_eq!(g[name], false, "{name}");
        }
    }

    #[test]
    fn mp2_catalogue_distinguishes_ordinary_and_retained_derivative_routes() {
        let document = capabilities_document().unwrap();
        let mp2 = document["methods"]
            .as_array()
            .unwrap()
            .iter()
            .find(|method| method["module"] == "qemicore_corr::mp2")
            .expect("compiled MP2 method card");
        let domain = mp2["validity"]["domain"].to_string();
        let limits = mp2["validity"]["limitations"].to_string();
        for scope in [
            "ordinary executor differentiates MP2 numerically",
            "complete displaced MP2 energies",
            "numerical gradients, Cartesian optimization and numerical frequencies",
        ] {
            assert!(domain.contains(scope), "{scope}");
        }
        for scope in [
            "No analytic MP2 derivatives",
            "Automatic-family derivatives",
            "IR/Raman remain unsupported",
            "unrestricted FNO is refused",
            "ROMP2) is not offered",
            "not an MP2 correlated density",
            "Physical accuracy certification",
        ] {
            assert!(limits.contains(scope), "{scope}");
        }
        assert!(!domain.contains("Energies only."));
        assert!(!limits.contains("No gradient."));
        assert!(!limits.contains("Automatic interaction selection, properties/resources"));
    }

    #[test]
    fn retained_frequency_capability_keeps_numerical_replay_and_refusal_scope() {
        let document = capabilities_document().unwrap();
        let f = &document["retained_interaction"]["frequencies"];
        assert_eq!(f["request"], "task.prop=frequencies");
        assert_eq!(f["provenance"], "freq.retained");
        assert_eq!(f["max_atoms"], 128);
        assert_eq!(f["max_aos"], 128);
        assert_eq!(f["gradient_step"], "task.step");
        assert_eq!(f["hessian_step"], "engine.hessian_step");
        assert_eq!(f["primary_properties_and_exports"], true);
        assert_eq!(f["file_export_cache"], "bypass");
        assert_eq!(
            f["cache_validation"],
            "complete-native-primary-inner-outer-modes-thermochemistry-replay"
        );
        assert_eq!(f["verification_in_progress"], false);
        for flag in [
            "analytic",
            "ir_raman",
            "automatic_family",
            "resp_ensemble",
            "minimum_saddle",
            "branch_continuity_certified",
            "physical_accuracy_certified",
            "external_resources_required",
        ] {
            assert_eq!(f[flag], false, "{flag}");
        }
    }

    #[test]
    fn v3000_import_capability_names_bounded_connectivity_and_label_scope() {
        let document = capabilities_document().expect("document");
        let import = &document["resp"]["topology_import"];
        assert_eq!(import["molfile_versions"], json!(["V2000", "V3000"]));
        assert_eq!(import["canonicalizes_to"], "task.resp_topology");
        let reader = &import["v3000"];
        assert_eq!(reader["elements"], "H-Rn");
        assert_eq!(reader["isotope_label_elements"], "H-Ar");
        assert_eq!(reader["maximum_atoms"], 256);
        assert_eq!(reader["maximum_logical_record_bytes"], 4096);
        assert_eq!(reader["bond_orders"], json!([1, 2, 3, 4]));
        assert_eq!(reader["isotope_labels_set_dynamics_masses"], false);
        assert_eq!(reader["coordinate_bond_perception"], false);
        assert_eq!(reader["external_resources_required"], false);
        assert_eq!(reader["verification_in_progress"], false);
    }

    #[test]
    fn retained_ionic_stockholder_capability_keeps_controls_and_native_cache_scope() {
        let document = capabilities_document().expect("document");
        let ionic = &document["retained_interaction"]["reference_ionic_stockholder"];
        assert_eq!(ionic["request"], "task.charges");
        assert_eq!(ionic["schemes"], json!(["hirshfeld-i"]));
        assert_eq!(ionic["result"], "props.hirshfeld_i");
        assert_eq!(ionic["convention"], "retained-native-ionic-stockholder/1");
        assert_eq!(ionic["atomic_method"], crate::hirshfeld_i::METHOD);
        assert_eq!(ionic["methods"], json!(["HF", "RHF", "UHF", "ROHF", "MP2"]));
        assert_eq!(
            ionic["density"],
            "full retained SCF reference; alpha plus beta for open shells"
        );
        assert_eq!(
            ionic["atomic_references"],
            "native integer-ion RHF/ROHF with analytic spherical averaging"
        );
        assert_eq!(
            ionic["atomic_reference_reuse"],
            "lazy, per element and integer electron count per partition"
        );
        assert_eq!(
            ionic["reference_electrons"],
            "Z-2..Z+2 clipped to 0..20; unavailable ions and extrapolation refused"
        );
        assert_eq!(ionic["grid"], "task.charge_grid");
        assert_eq!(ionic["controls"], "task.hirshfeld_i");
        assert_eq!(
            ionic["family_cache"],
            "complete-native-replay-preserving-convergence"
        );
        for field in [
            "additional_atomic_scf",
            "independent_grid",
            "whole_workspace_admission",
            "cycle_limited_results",
            "self_consistent_corruption_requires_native_audit",
        ] {
            assert_eq!(ionic[field], true, "{field}");
        }
        for field in [
            "additional_molecular_scf",
            "fixed_cache_nonconverged_reuse",
            "renormalized",
            "cm5",
            "external_resources_required",
            "physical_accuracy_certified",
            "verification_in_progress",
        ] {
            assert_eq!(ionic[field], false, "{field}");
        }
        assert_eq!(
            document["retained_interaction"]["reference_stockholder"]["hirshfeld_i"],
            false
        );
        assert_eq!(
            document["retained_interaction"]["verification_in_progress"],
            false
        );
    }

    #[test]
    fn retained_charge_capability_keeps_native_reference_scope() {
        let document = capabilities_document().expect("document");
        let interaction = &document["retained_interaction"];
        assert_eq!(
            interaction["reference_charge_schemes"],
            serde_json::json!([
                "chelpg",
                "mk",
                "resp",
                "resp-two-stage",
                "becke",
                "bader",
                "hirshfeld",
                "hirshfeld-i",
                "cm5"
            ])
        );
        let partitions = &interaction["reference_partitions"];
        assert_eq!(partitions["schemes"], serde_json::json!(["becke", "bader"]));
        assert_eq!(partitions["verification_in_progress"], false);
        assert_eq!(partitions["becke_independent_grid"], true);
        assert_eq!(partitions["bader_box_spacing_refinement"], true);
        assert_eq!(
            partitions["family_cache"],
            "complete-native-replay-preserving-refinement-stop"
        );
        assert_eq!(
            partitions["bader_max_grid_points"],
            qemicore_props::bader::MAX_POINTS
        );
        assert_eq!(partitions["additional_scf"], false);
        assert_eq!(partitions["physical_accuracy_certified"], false);
        assert_eq!(
            interaction["reference_resp_constraints"],
            serde_json::json!([
                "manual",
                "labelled-topology",
                "native-sdf-mol2-import",
                "mapped-conformer-sites"
            ])
        );
        assert_eq!(interaction["reference_resp_ensemble"], true);
        assert_eq!(
            interaction["reference_resp_ensemble_verification_in_progress"],
            false
        );
        let ensemble = &interaction["reference_resp_ensemble_limits"];
        assert_eq!(ensemble["maximum_conformers"], 64);
        assert_eq!(ensemble["maximum_additional_geometry_bytes"], 1 << 20);
        assert_eq!(
            ensemble["cache_validation"],
            "complete-native-ensemble-replay"
        );
        assert_eq!(
            interaction["reference_charges_verification_in_progress"],
            false
        );
        assert_eq!(interaction["external_resources_required"], false);
        assert_eq!(interaction["physical_accuracy_certified"], false);
        assert_eq!(
            interaction["property_density"],
            "full retained SCF reference, not correlated or active-space density"
        );
    }

    #[test]
    fn retained_interaction_capability_keeps_verified_scope_and_limits() {
        let document = capabilities_document().expect("document");
        let interaction = &document["retained_interaction"];
        assert_eq!(interaction["verification_in_progress"], false);
        assert_eq!(interaction["energy_verification_in_progress"], false);
        assert_eq!(interaction["same_interaction_scf_resource"], true);
        assert_eq!(interaction["resource_active_space"], true);
        assert_eq!(interaction["resource_active_space_open_shell"], false);
        assert_eq!(
            interaction["resource_active_space_selections"],
            serde_json::json!(["window", "natural", "entropy", "avas"])
        );
        assert_eq!(interaction["resource_allocation"], true);
        assert_eq!(interaction["resource_allocation_max_df_thresholds"], 128);
        assert_eq!(interaction["resource_parallel_factory"], true);
        assert_eq!(interaction["resource_spectral"], true);
        assert_eq!(
            interaction["resource_spectral_methods"],
            serde_json::json!(["HF", "RHF", "MP2"])
        );
        assert_eq!(interaction["resource_spectral_additional_threshold"], 0.0);
        assert_eq!(interaction["resource_sparsity"], true);
        assert_eq!(interaction["resource_sparsity_max_thresholds"], 64);
        assert_eq!(interaction["resource_sparsity_prunes_hamiltonian"], false);
        assert_eq!(interaction["reference_density_properties"], true);
        assert_eq!(
            interaction["reference_properties_verification_in_progress"],
            false
        );
        assert_eq!(interaction["property_max_electric_rank"], 4);
        assert_eq!(
            interaction["resource_parallel_factory_counts"],
            serde_json::json!([1, 2, 3, 4])
        );
        assert_eq!(interaction["external_resources_required"], false);
        assert_eq!(interaction["request"], "engine.interaction");
        assert_eq!(interaction["result"], "factorization.interaction");
        assert_eq!(
            interaction["kinds"],
            serde_json::json!(["spectral", "thc", "automatic"])
        );
        assert_eq!(
            interaction["properties"],
            serde_json::json!([
                "energy",
                "resource",
                "polarizability",
                "gradient",
                "optimize",
                "frequencies"
            ])
        );
        assert_eq!(interaction["max_aos"], 128);
        assert_eq!(interaction["max_atoms"], 128);
        assert_eq!(interaction["same_interaction_scf_mp2"], true);
        assert_eq!(interaction["restricted_fno"], true);
        assert_eq!(interaction["unrestricted_fno"], false);
        assert_eq!(interaction["rohf_mp2"], false);
        assert_eq!(interaction["physical_accuracy_certified"], false);
        assert_eq!(interaction["thc_rank_search"], true);
        assert_eq!(
            interaction["thc_rank_search_verification_in_progress"],
            false
        );
        assert_eq!(
            interaction["thc_rank_search_requires_full_overlap_rank"],
            true
        );
        assert_eq!(interaction["automatic_interaction_family_selection"], true);
        assert_eq!(
            interaction["automatic_family_verification_in_progress"],
            false
        );
        let family = &interaction["automatic_family"];
        assert_eq!(family["objective"], "logical_toffolis");
        assert_eq!(family["max_candidates"], 128);
        assert_eq!(family["properties"], serde_json::json!(["resource"]));
        assert_eq!(family["requires_full_overlap_rank"], true);
        assert_eq!(
            family["cache_validation"],
            "complete-native-candidate-replay"
        );
        assert!(
            family["limitations"]
                .as_str()
                .unwrap()
                .contains("no complete physical-accuracy certificate")
        );
    }

    #[test]
    fn named_isotope_capability_retains_verified_scope_and_limitations() {
        let document = capabilities_document().expect("document");
        let isotope = &document["named_isotopes"];
        assert_eq!(isotope["verification_in_progress"], false);
        assert_eq!(isotope["external_resources_required"], false);
        assert_eq!(isotope["dataset"], qemicore_mol::isotope::DATASET);
        assert_eq!(isotope["entries"], qemicore_mol::isotope::ENTRY_COUNT);
        assert_eq!(isotope["method"], crate::isotopes::METHOD);
        assert_eq!(isotope["license"], "CC-BY-3.0");
        assert_eq!(isotope["natural_abundances"], false);
        assert_eq!(isotope["uncertainty_propagation"], false);
        assert_eq!(isotope["requires"], "task.prop = frequencies");
    }

    #[test]
    fn compiled_registry_includes_native_crystallographic_apis() {
        let document = capabilities_document().expect("document");
        assert_eq!(
            document["periodic"]["symmetry"]["conventional"]["verification_in_progress"],
            false
        );
        assert_eq!(
            document["periodic"]["symmetry"]["space_group"]["verification_in_progress"],
            false
        );
        assert_eq!(
            document["periodic"]["symmetry"]["space_group"]["minimal_parameters"],
            true
        );
        assert_eq!(
            document["periodic"]["symmetry"]["space_group"]["parameter_method"],
            qemicore_pbc::wyckoff::parameters::METHOD
        );
        assert_eq!(
            document["periodic"]["symmetry"]["space_group"]["external_resources_required"],
            false
        );
        let methods = document["methods"].as_array().expect("methods");
        assert_eq!(
            document["periodic"]["symmetry"]["fit"]["method"],
            qemicore_pbc::hall::fit::METHOD
        );
        assert_eq!(
            document["periodic"]["symmetry"]["fit"]["external_resources_required"],
            false
        );
        assert_eq!(
            document["periodic"]["symmetry"]["fit"]["verification_in_progress"],
            false
        );
        assert_eq!(
            document["periodic"]["symmetry"]["fit"]["automatic_frame_discovery"],
            false
        );
        for (module, entries) in [
            (
                "qemicore_pbc::point_group",
                serde_json::json!(["classify()", "from_detection()"]),
            ),
            ("qemicore_pbc::primitive", serde_json::json!(["run()"])),
            ("qemicore_pbc::niggli", serde_json::json!(["run()"])),
            (
                "qemicore_pbc::niggli::crystal",
                serde_json::json!(["run()"]),
            ),
            ("qemicore_pbc::conventional", serde_json::json!(["run()"])),
            ("qemicore_pbc::origin", serde_json::json!(["run()"])),
            ("qemicore_pbc::hall", serde_json::json!(["run()"])),
            ("qemicore_pbc::hall::crystal", serde_json::json!(["run()"])),
            ("qemicore_pbc::hall::fit", serde_json::json!(["run()"])),
            (
                "qemicore_pbc::symmetry::lifted",
                serde_json::json!(["run()"]),
            ),
            ("qemicore_pbc::hall::matching", serde_json::json!(["run()"])),
            ("qemicore_pbc::wyckoff", serde_json::json!(["run()"])),
            ("qemicore_pbc::wyckoff::site", serde_json::json!(["run()"])),
            (
                "qemicore_pbc::wyckoff::parameters",
                serde_json::json!(["run()"]),
            ),
            (
                "qemicore_pbc::conventional::crystal",
                serde_json::json!(["run()"]),
            ),
        ] {
            let matching: Vec<_> = methods.iter().filter(|m| m["module"] == module).collect();
            assert_eq!(
                matching.len(),
                1,
                "{module} must be registered exactly once"
            );
            let method = matching[0];
            if module == "qemicore_pbc::hall::fit" {
                check_fitting_parameters(method);
            }
            if module == "qemicore_pbc::symmetry::lifted" {
                check_lifted_parameters(method);
            }
            assert_eq!(method["entry_points"], entries);
            assert_eq!(method["phase"], 1);
            assert_eq!(method["budget_terms"], serde_json::json!([]));
            let keys = method["citations"].as_array().expect("citations");
            assert!(!keys.is_empty());
            for key in keys {
                let key = key.as_str().expect("citation key");
                assert!(
                    qemicore_common::provenance::citation::CITATIONS
                        .iter()
                        .any(|citation| citation.key == key && citation.modules.contains(&module))
                );
            }
            assert!(method["no_budget_term"].is_string());
        }
    }

    fn check_fitting_parameters(method: &Value) {
        let parameters = method["parameters"].as_array().expect("fit parameters");
        assert_eq!(parameters.len(), 2);
        for (name, expected) in [
            (
                "maximum_allowed_strain",
                qemicore_pbc::hall::fit::MAX_ALLOWED_STRAIN.to_string(),
            ),
            ("metric_validation_relative", "1e-10".into()),
        ] {
            let entries: Vec<_> = parameters.iter().filter(|p| p["name"] == name).collect();
            assert_eq!(entries.len(), 1);
            assert_eq!(entries[0]["default"], expected);
        }
    }

    fn check_lifted_parameters(method: &Value) {
        let parameters = method["parameters"].as_array().expect("lifted parameters");
        assert_eq!(parameters.len(), 2);
        for (name, expected) in [
            (
                "maximum_group_order",
                qemicore_pbc::symmetry::lifted::MAX_ORDER.to_string(),
            ),
            (
                "maximum_rotation_coefficient",
                qemicore_pbc::symmetry::lifted::MAX_ROTATION_COEFFICIENT.to_string(),
            ),
        ] {
            let entries: Vec<_> = parameters.iter().filter(|p| p["name"] == name).collect();
            assert_eq!(entries.len(), 1);
            assert_eq!(entries[0]["default"], expected);
        }
    }

    #[test]
    fn candidate_pool_registry_does_not_claim_automatic_group_discovery() {
        let document = capabilities_document().expect("document");
        let module = "qemicore_pbc::symmetry::candidates";
        let methods = document["methods"].as_array().expect("methods");
        let entries: Vec<_> = methods.iter().filter(|m| m["module"] == module).collect();
        assert_eq!(entries.len(), 1);
        let method = entries[0];
        assert_eq!(method["entry_points"], serde_json::json!(["run()"]));
        assert_eq!(method["phase"], 1);
        assert_eq!(method["budget_terms"], serde_json::json!([]));
        assert!(method["no_budget_term"].is_string());
        let parameters = method["parameters"].as_array().expect("parameters");
        assert_eq!(parameters.len(), 2);
        for (name, expected) in [
            (
                "maximum_principal_strain",
                qemicore_pbc::symmetry::candidates::MAX_STRAIN.to_string(),
            ),
            (
                "maximum_rotation_coefficient",
                qemicore_pbc::symmetry::lifted::MAX_ROTATION_COEFFICIENT.to_string(),
            ),
        ] {
            let entries: Vec<_> = parameters.iter().filter(|p| p["name"] == name).collect();
            assert_eq!(entries.len(), 1);
            assert_eq!(entries[0]["default"], expected);
        }
        for key in [
            "qemicore_guarded_rotation_bounds",
            "rust_binary64_endpoints",
        ] {
            assert!(
                method["citations"]
                    .as_array()
                    .expect("citations")
                    .iter()
                    .any(|v| v == key)
            );
            assert!(
                qemicore_common::provenance::citation::CITATIONS
                    .iter()
                    .any(|citation| citation.key == key && citation.modules.contains(&module))
            );
        }
        assert!(
            method["validity"]["limitations"]
                .as_array()
                .expect("limitations")
                .iter()
                .any(|v| v
                    .as_str()
                    .is_some_and(|s| s.contains("infinite-order shear")))
        );
        assert_eq!(
            document["periodic"]["symmetry"]["fit"]["automatic_frame_discovery"],
            false
        );
        assert_eq!(
            document["periodic"]["symmetry"]["fit"]["accuracy_certified"],
            false
        );
    }

    #[test]
    fn site_edge_pool_registry_keeps_bijection_and_fitting_claims_separate() {
        let document = capabilities_document().expect("document");
        let module = "qemicore_pbc::symmetry::site_candidates";
        let methods = document["methods"].as_array().expect("methods");
        let entries: Vec<_> = methods.iter().filter(|m| m["module"] == module).collect();
        assert_eq!(entries.len(), 1);
        let method = entries[0];
        assert_eq!(method["entry_points"], serde_json::json!(["run()"]));
        assert_eq!(method["phase"], 1);
        assert_eq!(method["budget_terms"], serde_json::json!([]));
        for (name, expected) in [
            (
                "maximum_principal_strain",
                qemicore_pbc::symmetry::candidates::MAX_STRAIN.to_string(),
            ),
            (
                "maximum_rotation_coefficient",
                qemicore_pbc::symmetry::lifted::MAX_ROTATION_COEFFICIENT.to_string(),
            ),
        ] {
            let parameters = method["parameters"].as_array().expect("parameters");
            let found: Vec<_> = parameters.iter().filter(|p| p["name"] == name).collect();
            assert_eq!(found.len(), 1);
            assert_eq!(found[0]["default"], expected);
        }
        for key in ["qemicore_anchored_site_bounds", "rust_binary64_endpoints"] {
            assert!(
                method["citations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v == key)
            );
            assert!(
                qemicore_common::provenance::citation::CITATIONS
                    .iter()
                    .any(|citation| citation.key == key && citation.modules.contains(&module))
            );
        }
        assert!(
            method["validity"]["limitations"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v
                    .as_str()
                    .is_some_and(|s| s.contains("not a bijection or symmetry group")))
        );
        assert_eq!(
            document["periodic"]["symmetry"]["fit"]["automatic_frame_discovery"],
            false
        );
        assert_eq!(
            document["periodic"]["symmetry"]["fit"]["accuracy_certified"],
            false
        );
    }

    #[test]
    fn action_group_registry_does_not_claim_physical_fitting_or_primitive_discovery() {
        let document = capabilities_document().expect("document");
        let module = "qemicore_pbc::symmetry::action_groups";
        let methods = document["methods"].as_array().expect("methods");
        let entries: Vec<_> = methods.iter().filter(|m| m["module"] == module).collect();
        assert_eq!(entries.len(), 1);
        let method = entries[0];
        assert_eq!(method["entry_points"], serde_json::json!(["run()"]));
        assert_eq!(method["phase"], 1);
        assert_eq!(method["budget_terms"], serde_json::json!([]));
        for (name, expected) in [
            (
                "maximum_principal_strain",
                qemicore_pbc::symmetry::candidates::MAX_STRAIN.to_string(),
            ),
            (
                "maximum_rotation_coefficient",
                qemicore_pbc::symmetry::lifted::MAX_ROTATION_COEFFICIENT.to_string(),
            ),
            (
                "maximum_group_order",
                qemicore_pbc::symmetry::lifted::MAX_ORDER.to_string(),
            ),
        ] {
            let parameters = method["parameters"].as_array().expect("parameters");
            let found: Vec<_> = parameters.iter().filter(|p| p["name"] == name).collect();
            assert_eq!(found.len(), 1);
            assert_eq!(found[0]["default"], expected);
        }
        for key in [
            "qemicore_anchored_action_groups",
            "qemicore_anchored_site_bounds",
            "rust_binary64_endpoints",
        ] {
            assert!(
                method["citations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v == key)
            );
            assert!(
                qemicore_common::provenance::citation::CITATIONS
                    .iter()
                    .any(|citation| citation.key == key && citation.modules.contains(&module))
            );
        }
        assert!(
            method["validity"]["limitations"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v
                    .as_str()
                    .is_some_and(|s| s.contains("not physical symmetry selection")))
        );
        for flag in [
            "automatic_frame_discovery",
            "accuracy_certified",
            "external_resources_required",
        ] {
            assert_eq!(document["periodic"]["symmetry"]["fit"][flag], false);
        }
    }

    #[test]
    fn joint_fit_registry_keeps_bounded_witness_separate_from_automatic_discovery() {
        let document = capabilities_document().expect("document");
        let module = "qemicore_pbc::symmetry::joint_fit";
        let entries: Vec<_> = document["methods"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["module"] == module)
            .collect();
        assert_eq!(entries.len(), 1);
        let method = entries[0];
        assert_eq!(
            method["entry_points"],
            serde_json::json!(["attempt()", "attempt_observed()", "run()", "run_observed()"])
        );
        assert_eq!(method["phase"], 1);
        assert_eq!(method["budget_terms"], serde_json::json!([]));
        let parameters = method["parameters"].as_array().unwrap();
        assert_eq!(parameters.len(), 1);
        let value: f64 = parameters[0]["default"].as_str().unwrap().parse().unwrap();
        assert_eq!(
            value.to_bits(),
            qemicore_pbc::symmetry::joint_fit::FRAME_RESIDUAL.to_bits()
        );
        assert!(
            method["validity"]["limitations"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v
                    .as_str()
                    .is_some_and(|s| s.contains("Failure is not a proof of infeasibility")))
        );
        assert!(
            method["validity"]["limitations"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v
                    .as_str()
                    .is_some_and(|s| s.contains("Only iteration-loop exhaustion")))
        );
        for key in [
            "qemicore_joint_inverse_metric",
            "boyd_vandenberghe_convex_2004",
            "bauschke_dykstra_2020",
        ] {
            assert!(
                method["citations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v == key)
            );
        }
        for flag in [
            "automatic_frame_discovery",
            "accuracy_certified",
            "external_resources_required",
        ] {
            assert_eq!(document["periodic"]["symmetry"]["fit"][flag], false);
        }
    }

    #[test]
    fn translation_frame_registry_preserves_all_observation_obligations() {
        let document = capabilities_document().expect("document");
        let entries: Vec<_> = document["methods"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|method| method["module"] == "qemicore_pbc::symmetry::translation_frame")
            .collect();
        assert_eq!(entries.len(), 1);
        let method = entries[0];
        assert_eq!(
            method["entry_points"],
            serde_json::json!(["run()", "classify()"])
        );
        assert_eq!(method["phase"], 1);
        assert_eq!(method["budget_terms"], serde_json::json!([]));
        assert_eq!(
            method["parameters"][0]["default"],
            qemicore_pbc::symmetry::lifted::MAX_ORDER.to_string()
        );
        assert_eq!(
            method["citations"],
            serde_json::json!(["qemicore_translation_frame"])
        );
        assert!(
            method["validity"]["limitations"]
                .as_array()
                .unwrap()
                .iter()
                .any(|value| value.as_str().is_some_and(
                    |text| text.contains("representative-only fitting is not authorized")
                ))
        );
        assert!(
            method["validity"]["limitations"]
                .as_array()
                .unwrap()
                .iter()
                .any(|value| value
                    .as_str()
                    .is_some_and(|text| text.contains("All unresolved errors remain errors")))
        );
        for flag in [
            "automatic_frame_discovery",
            "accuracy_certified",
            "external_resources_required",
        ] {
            assert_eq!(document["periodic"]["symmetry"]["fit"][flag], false);
        }
    }

    #[test]
    fn primitive_fit_registry_requires_original_source_bounds_without_discovery_claims() {
        let document = capabilities_document().expect("document");
        let entries: Vec<_> = document["methods"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|method| method["module"] == "qemicore_pbc::symmetry::joint_fit::primitive")
            .collect();
        assert_eq!(entries.len(), 1);
        let method = entries[0];
        assert_eq!(
            method["entry_points"],
            serde_json::json!(["attempt()", "run()"])
        );
        assert!(
            method["validity"]["limitations"]
                .as_array()
                .unwrap()
                .iter()
                .any(|value| value
                    .as_str()
                    .is_some_and(|text| text.contains("Only primitive iteration-loop exhaustion")))
        );
        assert_eq!(method["phase"], 1);
        assert_eq!(method["budget_terms"], serde_json::json!([]));
        assert!(
            method["citations"]
                .as_array()
                .unwrap()
                .iter()
                .any(|key| key == "qemicore_primitive_composition")
        );
        assert!(
            method["validity"]["limitations"]
                .as_array()
                .unwrap()
                .iter()
                .any(|value| value.as_str().is_some_and(
                    |text| text.contains("rounded primitive witness alone is insufficient")
                ))
        );
        let guard: f64 = method["parameters"][0]["default"]
            .as_str()
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(
            guard.to_bits(),
            qemicore_pbc::symmetry::joint_fit::FRAME_RESIDUAL.to_bits()
        );
        for flag in [
            "automatic_frame_discovery",
            "accuracy_certified",
            "external_resources_required",
        ] {
            assert_eq!(document["periodic"]["symmetry"]["fit"][flag], false);
        }
    }

    #[test]
    fn primitive_search_registry_keeps_candidate_groups_separate_from_physical_selection() {
        let document = capabilities_document().expect("document");
        let entries: Vec<_> = document["methods"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["module"] == "qemicore_pbc::symmetry::primitive_search")
            .collect();
        assert_eq!(entries.len(), 1);
        let method = entries[0];
        assert_eq!(method["entry_points"], serde_json::json!(["run()"]));
        assert_eq!(method["phase"], 1);
        assert_eq!(method["budget_terms"], serde_json::json!([]));
        assert_eq!(
            method["citations"],
            serde_json::json!(["qemicore_guarded_primitive_search"])
        );
        for required in [
            "Every original observation",
            "Unresolved fitting is not proof of infeasibility",
            "no partial group list or P1 fallback",
        ] {
            assert!(
                method["validity"]["limitations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v.as_str().is_some_and(|s| s.contains(required)))
            );
        }
        for flag in [
            "automatic_frame_discovery",
            "accuracy_certified",
            "external_resources_required",
        ] {
            assert_eq!(document["periodic"]["symmetry"]["fit"][flag], false);
        }
    }

    #[test]
    fn translation_search_registry_does_not_select_a_physical_primitive_frame() {
        let document = capabilities_document().expect("document");
        let entries: Vec<_> = document["methods"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["module"] == "qemicore_pbc::symmetry::translation_search")
            .collect();
        assert_eq!(entries.len(), 1);
        let method = entries[0];
        assert_eq!(method["entry_points"], serde_json::json!(["run()"]));
        assert_eq!(method["phase"], 1);
        assert_eq!(method["budget_terms"], serde_json::json!([]));
        assert_eq!(
            method["citations"],
            serde_json::json!(["qemicore_translation_search"])
        );
        for required in [
            "No rotation pool",
            "not automatically proof of infeasibility",
            "every nonmaximal group",
        ] {
            assert!(
                method["validity"]["limitations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v.as_str().is_some_and(|s| s.contains(required)))
            );
        }
        for flag in [
            "automatic_frame_discovery",
            "accuracy_certified",
            "external_resources_required",
        ] {
            assert_eq!(document["periodic"]["symmetry"]["fit"][flag], false);
        }
    }

    #[test]
    fn translation_frames_registry_preserves_all_outcomes_without_physical_selection() {
        let document = capabilities_document().expect("document");
        let entries: Vec<_> = document["methods"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["module"] == "qemicore_pbc::symmetry::translation_frames")
            .collect();
        assert_eq!(entries.len(), 1);
        let method = entries[0];
        assert_eq!(method["entry_points"], serde_json::json!(["run()"]));
        assert_eq!(method["phase"], 1);
        assert_eq!(method["budget_terms"], serde_json::json!([]));
        assert_eq!(
            method["citations"],
            serde_json::json!(["qemicore_translation_frames"])
        );
        assert_eq!(
            method["parameters"][0]["default"],
            qemicore_pbc::symmetry::lifted::MAX_ORDER.to_string()
        );
        for required in [
            "No physical primitive-cell selection",
            "Every candidate outcome is retained",
            "All unresolved errors propagate",
            "borrows the original search family",
            "Every original observation",
        ] {
            assert!(
                method["validity"]["limitations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|value| value.as_str().is_some_and(|text| text.contains(required)))
            );
        }
        for flag in [
            "automatic_frame_discovery",
            "accuracy_certified",
            "external_resources_required",
        ] {
            assert_eq!(document["periodic"]["symmetry"]["fit"][flag], false);
        }
    }

    #[test]
    fn primitive_searches_registry_preserves_inherited_bounds_and_all_outcomes() {
        let document = capabilities_document().expect("document");
        let entries: Vec<_> = document["methods"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["module"] == "qemicore_pbc::symmetry::primitive_searches")
            .collect();
        assert_eq!(entries.len(), 1);
        let method = entries[0];
        assert_eq!(method["entry_points"], serde_json::json!(["run()"]));
        assert_eq!(method["phase"], 1);
        assert_eq!(method["budget_terms"], serde_json::json!([]));
        assert_eq!(
            method["citations"],
            serde_json::json!(["qemicore_primitive_searches"])
        );
        for required in [
            "No physical symmetry selection",
            "Every outcome is retained",
            "All unresolved errors propagate",
            "borrows the original frame family",
            "Every original observation",
            "Nested retained reservations",
        ] {
            assert!(
                method["validity"]["limitations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|value| value.as_str().is_some_and(|text| text.contains(required)))
            );
        }
        for flag in [
            "automatic_frame_discovery",
            "accuracy_certified",
            "external_resources_required",
        ] {
            assert_eq!(document["periodic"]["symmetry"]["fit"][flag], false);
        }
    }

    #[test]
    fn primitive_fits_registry_retains_unresolved_competitors_without_selection_claims() {
        let document = capabilities_document().expect("document");
        let entries: Vec<_> = document["methods"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["module"] == "qemicore_pbc::symmetry::primitive_fits")
            .collect();
        assert_eq!(entries.len(), 1);
        let method = entries[0];
        assert_eq!(method["entry_points"], serde_json::json!(["run()"]));
        assert_eq!(method["phase"], 1);
        assert_eq!(method["budget_terms"], serde_json::json!([]));
        assert_eq!(
            method["citations"],
            serde_json::json!(["qemicore_primitive_fits"])
        );
        for required in [
            "No physical symmetry selection",
            "Every original observation",
            "Every fitted, iteration-unresolved",
            "Exact affine-collision witnesses",
            "All other errors propagate",
            "borrows the original search family",
        ] {
            assert!(
                method["validity"]["limitations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|value| value.as_str().is_some_and(|text| text.contains(required)))
            );
        }
        for flag in [
            "automatic_frame_discovery",
            "accuracy_certified",
            "external_resources_required",
        ] {
            assert_eq!(document["periodic"]["symmetry"]["fit"][flag], false);
        }
    }

    #[test]
    fn automatic_symmetry_registry_distinguishes_job_diagnostics_from_physical_certificates() {
        let document = capabilities_document().expect("document");
        let entries: Vec<_> = document["methods"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["module"] == "qemicore_pbc::symmetry::automatic")
            .collect();
        assert_eq!(entries.len(), 1);
        let method = entries[0];
        assert_eq!(
            method["entry_points"],
            serde_json::json!(["run()", "run_report()"])
        );
        assert_eq!(method["phase"], 1);
        assert_eq!(method["budget_terms"], serde_json::json!([]));
        assert_eq!(
            method["citations"],
            serde_json::json!(["qemicore_automatic_symmetry"])
        );
        for required in [
            "workflow adapter owns ordinary-job",
            "No nearest or unique geometry",
            "Consumer allocations and external side effects",
            "including unresolved and ambiguity",
            "isolated-stage reservation",
        ] {
            assert!(
                method["validity"]["limitations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v.as_str().is_some_and(|s| s.contains(required)))
            );
        }
        for flag in [
            "automatic_frame_discovery",
            "accuracy_certified",
            "external_resources_required",
        ] {
            assert_eq!(document["periodic"]["symmetry"]["fit"][flag], false);
        }
        let automatic = &document["periodic"]["automatic_symmetry"];
        assert_eq!(automatic["request"], "cell.automatic_symmetry");
        assert_eq!(automatic["result"], "cell.automatic_symmetry");
        assert_eq!(automatic["automatic_frame_discovery"], true);
        for flag in [
            "workspace_in_scientific_identity",
            "accuracy_certified",
            "nearest_or_unique_fit",
            "external_resources_required",
            "verification_in_progress",
        ] {
            assert_eq!(automatic[flag], false);
        }
        // The cleared flag names what it was cleared on, and the identity-only
        // selection is told apart from the unselected outcome.
        for (key, required) in [
            ("identity_only_selection", "one operation and no warning"),
            ("identity_only_selection", "never replaced by the identity"),
            ("acceptance_scope", "142 space-group types"),
            ("acceptance_scope", "larger settings unexercised"),
        ] {
            assert!(
                automatic[key]
                    .as_str()
                    .is_some_and(|s| s.contains(required)),
                "{key}"
            );
        }
    }

    #[test]
    fn witnessed_selection_registry_keeps_representative_policy_and_job_scope_explicit() {
        let document = capabilities_document().expect("document");
        let entries: Vec<_> = document["methods"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| {
                m["module"] == "qemicore_pbc::symmetry::joint_fit::source::family::selection"
            })
            .collect();
        assert_eq!(entries.len(), 1);
        let method = entries[0];
        assert_eq!(method["entry_points"], serde_json::json!(["run()"]));
        assert_eq!(method["phase"], 1);
        assert_eq!(method["budget_terms"], serde_json::json!([]));
        assert_eq!(
            method["citations"],
            serde_json::json!(["qemicore_source_selection"])
        );
        for required in [
            "within the supplied complete candidate family",
            "No nearest or unique geometry",
            "one common donor",
            "original unresolved attempts remain accessible",
            "per_comparison",
        ] {
            assert!(
                method["validity"]["limitations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v.as_str().is_some_and(|s| s.contains(required)))
            );
        }
        for flag in [
            "automatic_frame_discovery",
            "accuracy_certified",
            "external_resources_required",
        ] {
            assert_eq!(document["periodic"]["symmetry"]["fit"][flag], false);
        }
    }

    #[test]
    fn affine_containment_registry_does_not_replace_physical_selection_or_site_actions() {
        let document = capabilities_document().expect("document");
        let entries: Vec<_> = document["methods"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["module"] == "qemicore_pbc::symmetry::affine_canonical::containment")
            .collect();
        assert_eq!(entries.len(), 1);
        let method = entries[0];
        assert_eq!(method["entry_points"], serde_json::json!(["run()"]));
        assert_eq!(method["phase"], 1);
        assert_eq!(method["budget_terms"], serde_json::json!([]));
        assert_eq!(
            method["citations"],
            serde_json::json!(["qemicore_affine_containment"])
        );
        for required in [
            "No physical winner selection",
            "site-action equivalence",
            "Equal supplied operation counts",
            "only when exact directional origin inclusion succeeds",
        ] {
            assert!(
                method["validity"]["limitations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v.as_str().is_some_and(|s| s.contains(required)))
            );
        }
        for flag in [
            "automatic_frame_discovery",
            "accuracy_certified",
            "external_resources_required",
        ] {
            assert_eq!(document["periodic"]["symmetry"]["fit"][flag], false);
        }
    }

    #[test]
    fn exact_origin_inclusion_registry_keeps_directional_algebra_separate_from_selection() {
        let document = capabilities_document().expect("document");
        let entries: Vec<_> = document["methods"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["module"] == "qemicore_pbc::origin::exact::inclusion")
            .collect();
        assert_eq!(entries.len(), 1);
        let method = entries[0];
        assert_eq!(method["entry_points"], serde_json::json!(["run()"]));
        assert_eq!(method["phase"], 1);
        assert_eq!(method["budget_terms"], serde_json::json!([]));
        assert_eq!(
            method["citations"],
            serde_json::json!(["qemicore_exact_origin_inclusion"])
        );
        for required in [
            "No physical winner selection",
            "not physical fitting infeasibility",
            "Group closure",
            "Extra target operations",
        ] {
            assert!(
                method["validity"]["limitations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v.as_str().is_some_and(|s| s.contains(required)))
            );
        }
        for flag in [
            "automatic_frame_discovery",
            "accuracy_certified",
            "external_resources_required",
        ] {
            assert_eq!(document["periodic"]["symmetry"]["fit"][flag], false);
        }
    }

    #[test]
    fn source_family_cross_registry_preserves_unresolved_without_selection_claims() {
        let document = capabilities_document().expect("document");
        let entries: Vec<_> = document["methods"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["module"] == "qemicore_pbc::symmetry::joint_fit::source::family::cross")
            .collect();
        assert_eq!(entries.len(), 1);
        let method = entries[0];
        assert_eq!(method["entry_points"], serde_json::json!(["run()"]));
        assert_eq!(method["phase"], 1);
        assert_eq!(method["budget_terms"], serde_json::json!([]));
        assert_eq!(
            method["citations"],
            serde_json::json!(["qemicore_source_family_cross"])
        );
        for required in [
            "No physical winner selection",
            "never candidate infeasibility",
            "No donors",
            "Exact settings are inherited",
        ] {
            assert!(
                method["validity"]["limitations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v.as_str().is_some_and(|s| s.contains(required)))
            );
        }
        for flag in [
            "automatic_frame_discovery",
            "accuracy_certified",
            "external_resources_required",
        ] {
            assert_eq!(document["periodic"]["symmetry"]["fit"][flag], false);
        }
    }

    #[test]
    fn stored_source_validation_registry_never_claims_candidate_infeasibility() {
        let document = capabilities_document().expect("document");
        let entries: Vec<_> = document["methods"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["module"] == "qemicore_pbc::symmetry::joint_fit::source::validation")
            .collect();
        assert_eq!(entries.len(), 1);
        let method = entries[0];
        assert_eq!(method["entry_points"], serde_json::json!(["run()"]));
        assert_eq!(method["phase"], 1);
        assert_eq!(method["budget_terms"], serde_json::json!([]));
        assert_eq!(
            method["citations"],
            serde_json::json!(["qemicore_source_validation"])
        );
        for required in [
            "never candidate infeasibility",
            "No automatic family-level witness reuse",
            "Equal ideal constraints alone",
        ] {
            assert!(
                method["validity"]["limitations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v.as_str().is_some_and(|s| s.contains(required)))
            );
        }
        for flag in [
            "automatic_frame_discovery",
            "accuracy_certified",
            "external_resources_required",
        ] {
            assert_eq!(document["periodic"]["symmetry"]["fit"][flag], false);
        }
    }

    #[test]
    fn source_fit_family_registry_preserves_all_outcomes_without_selection_claims() {
        let document = capabilities_document().expect("document");
        let entries: Vec<_> = document["methods"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["module"] == "qemicore_pbc::symmetry::joint_fit::source::family")
            .collect();
        assert_eq!(entries.len(), 1);
        let method = entries[0];
        assert_eq!(method["entry_points"], serde_json::json!(["run()"]));
        assert_eq!(method["phase"], 1);
        assert_eq!(method["budget_terms"], serde_json::json!([]));
        assert_eq!(
            method["citations"],
            serde_json::json!(["qemicore_source_fit_family"])
        );
        for required in [
            "No physical winner selection",
            "Every iteration-unresolved competitor",
            "without an incomplete prefix",
        ] {
            assert!(
                method["validity"]["limitations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v.as_str().is_some_and(|s| s.contains(required)))
            );
        }
        for flag in [
            "automatic_frame_discovery",
            "accuracy_certified",
            "external_resources_required",
        ] {
            assert_eq!(document["periodic"]["symmetry"]["fit"][flag], false);
        }
    }

    #[test]
    fn original_source_fit_registry_retains_unresolved_and_selection_limits() {
        let document = capabilities_document().expect("document");
        let entries: Vec<_> = document["methods"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["module"] == "qemicore_pbc::symmetry::joint_fit::source")
            .collect();
        assert_eq!(entries.len(), 1);
        let method = entries[0];
        assert_eq!(method["entry_points"], serde_json::json!(["attempt()"]));
        assert_eq!(method["phase"], 1);
        assert_eq!(method["budget_terms"], serde_json::json!([]));
        assert_eq!(
            method["citations"],
            serde_json::json!(["qemicore_source_fit"])
        );
        for required in [
            "No automatic physical-group selection",
            "unresolved, not infeasibility",
            "do not authorize reusing",
        ] {
            assert!(
                method["validity"]["limitations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v.as_str().is_some_and(|s| s.contains(required)))
            );
        }
        for flag in [
            "automatic_frame_discovery",
            "accuracy_certified",
            "external_resources_required",
        ] {
            assert_eq!(document["periodic"]["symmetry"]["fit"][flag], false);
        }
    }

    #[test]
    fn source_site_projector_registry_does_not_claim_physical_fitting() {
        let document = capabilities_document().expect("document");
        let entries: Vec<_> = document["methods"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| {
                m["module"] == "qemicore_pbc::symmetry::affine_canonical::constraints::projector"
            })
            .collect();
        assert_eq!(entries.len(), 1);
        let method = entries[0];
        assert_eq!(method["entry_points"], serde_json::json!(["run()"]));
        assert_eq!(method["phase"], 1);
        assert_eq!(method["budget_terms"], serde_json::json!([]));
        assert_eq!(
            method["citations"],
            serde_json::json!(["qemicore_site_projector"])
        );
        for required in [
            "No physical fitter",
            "failure is unresolved",
            "no exact direction is silently dropped",
        ] {
            assert!(
                method["validity"]["limitations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v.as_str().is_some_and(|s| s.contains(required)))
            );
        }
        for flag in [
            "automatic_frame_discovery",
            "accuracy_certified",
            "external_resources_required",
        ] {
            assert_eq!(document["periodic"]["symmetry"]["fit"][flag], false);
        }
    }

    #[test]
    fn source_site_rows_registry_keeps_ideal_algebra_separate_from_physical_selection() {
        let document = capabilities_document().expect("document");
        let entries: Vec<_> = document["methods"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["module"] == "qemicore_pbc::symmetry::affine_canonical::constraints")
            .collect();
        assert_eq!(entries.len(), 1);
        let method = entries[0];
        assert_eq!(method["entry_points"], serde_json::json!(["run()"]));
        assert_eq!(method["phase"], 1);
        assert_eq!(method["budget_terms"], serde_json::json!([]));
        assert_eq!(
            method["citations"],
            serde_json::json!(["qemicore_site_constraints"])
        );
        for required in [
            "No physical symmetry selection",
            "do not establish equal floating validation regions",
            "unresolved competitors must not be discarded",
            "remain outer unresolved errors",
            "same original source identity and order",
        ] {
            assert!(
                method["validity"]["limitations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|value| value.as_str().is_some_and(|text| text.contains(required)))
            );
        }
        for flag in [
            "automatic_frame_discovery",
            "accuracy_certified",
            "external_resources_required",
        ] {
            assert_eq!(document["periodic"]["symmetry"]["fit"][flag], false);
        }
    }

    #[test]
    fn affine_compare_registry_does_not_claim_physical_selection_or_geometry_equivalence() {
        let document = capabilities_document().expect("document");
        let entries: Vec<_> = document["methods"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["module"] == "qemicore_pbc::symmetry::affine_canonical::compare")
            .collect();
        assert_eq!(entries.len(), 1);
        let method = entries[0];
        assert_eq!(method["entry_points"], serde_json::json!(["run()"]));
        assert_eq!(method["phase"], 1);
        assert_eq!(method["budget_terms"], serde_json::json!([]));
        assert_eq!(
            method["citations"],
            serde_json::json!(["qemicore_affine_compare"])
        );
        for required in [
            "No physical symmetry selection",
            "does not establish site-action or fitted-geometry equivalence",
            "unresolved competitors must not be discarded",
            "remain outer unresolved errors",
        ] {
            assert!(
                method["validity"]["limitations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|value| value.as_str().is_some_and(|text| text.contains(required)))
            );
        }
        for flag in [
            "automatic_frame_discovery",
            "accuracy_certified",
            "external_resources_required",
        ] {
            assert_eq!(document["periodic"]["symmetry"]["fit"][flag], false);
        }
    }

    #[test]
    fn affine_canonical_registry_keeps_representation_separate_from_selection() {
        let document = capabilities_document().expect("document");
        let entries: Vec<_> = document["methods"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["module"] == "qemicore_pbc::symmetry::affine_canonical")
            .collect();
        assert_eq!(entries.len(), 1);
        let method = entries[0];
        assert!(
            method["algorithm"]
                .as_str()
                .unwrap()
                .contains("unwrapped numerators alongside wrapped affine residues")
        );
        assert_eq!(method["entry_points"], serde_json::json!(["run()"]));
        assert_eq!(method["phase"], 1);
        assert_eq!(method["budget_terms"], serde_json::json!([]));
        assert_eq!(
            method["citations"],
            serde_json::json!(["qemicore_affine_canonical"])
        );
        for required in [
            "No physical symmetry selection",
            "do not establish site-action equivalence",
            "unresolved competitors must not be discarded",
            "failures remain outer errors",
        ] {
            assert!(
                method["validity"]["limitations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|value| value.as_str().is_some_and(|text| text.contains(required)))
            );
        }
        for flag in [
            "automatic_frame_discovery",
            "accuracy_certified",
            "external_resources_required",
        ] {
            assert_eq!(document["periodic"]["symmetry"]["fit"][flag], false);
        }
    }

    #[test]
    fn exact_origin_registry_distinguishes_exact_absence_from_unresolved_errors() {
        let document = capabilities_document().expect("document");
        let entries: Vec<_> = document["methods"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["module"] == "qemicore_pbc::origin::exact")
            .collect();
        assert_eq!(entries.len(), 1);
        let method = entries[0];
        assert_eq!(method["entry_points"], serde_json::json!(["run()"]));
        assert_eq!(method["phase"], 1);
        assert_eq!(method["budget_terms"], serde_json::json!([]));
        assert_eq!(
            method["citations"],
            serde_json::json!(["qemicore_exact_origin"])
        );
        for required in [
            "No physical symmetry selection",
            "Completed absence proves exact same-basis non-equivalence only",
            "Overflow and work exhaustion remain unresolved outer errors",
            "existing floating origin API is unchanged",
        ] {
            assert!(
                method["validity"]["limitations"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|value| value.as_str().is_some_and(|text| text.contains(required)))
            );
        }
        for flag in [
            "automatic_frame_discovery",
            "accuracy_certified",
            "external_resources_required",
        ] {
            assert_eq!(document["periodic"]["symmetry"]["fit"][flag], false);
        }
    }

    /// The document is a pure function of the build, names every property
    /// the executor dispatches on and every code the catalogue publishes, and
    /// carries the cards' methods.
    #[test]
    fn the_document_is_complete_and_deterministic() {
        let a = capabilities_document().expect("document");
        let b = capabilities_document().expect("document");
        assert_eq!(a, b);
        assert_eq!(a["schema"], CAPABILITIES_SCHEMA);
        let properties: Vec<&str> = a["properties"]
            .as_array()
            .expect("array")
            .iter()
            .map(|v| v.as_str().expect("str"))
            .collect();
        assert_eq!(properties, PROPERTIES);
        let methods = a["methods"].as_array().expect("array");
        assert!(methods.len() >= 10, "{} methods", methods.len());
        assert!(
            methods
                .iter()
                .all(|m| m["name"].is_string() && m["parameters"].is_array())
        );
        let listed: Vec<&str> = a["error_codes"]["codes"]
            .as_array()
            .expect("array")
            .iter()
            .map(|c| c["code"].as_str().expect("str"))
            .collect();
        for entry in code_catalogue_document().codes {
            assert!(
                listed.contains(&entry.code.as_str()),
                "{} missing",
                entry.code
            );
        }
        let bases = a["basis_sets"].as_array().expect("array");
        assert!(bases.iter().any(|b| b == "cc-pVDZ"));
        let bits = &a["resource_encoding"];
        assert_eq!(bits["thc"]["path"], "task.encoding.thc");
        assert!(bits["thc"]["default"].is_null());
        assert_eq!(
            bits["thc"]["max_iterations"],
            qemicore_resource::thc::Settings::default().max_iterations
        );
        assert_eq!(bits["thc"]["automatic_rank_selection"], true);
        assert_eq!(bits["thc"]["chemical_accuracy_certified"], false);
        assert_eq!(
            bits["coefficient_precision"]["method"],
            qemicore_resource::encoding::sf_precision::METHOD
        );
        assert_eq!(
            bits["coefficient_precision"]["complete_circuit_accuracy_certified"],
            false
        );
        assert_eq!(
            bits["coefficient_bits"]["default"],
            qemicore_resource::encoding::DEFAULT_COEFFICIENT_BITS
        );
        assert_eq!(
            bits["rotation_bits"]["default"],
            qemicore_resource::encoding::DEFAULT_ROTATION_BITS
        );
        assert_eq!(
            bits["rotation_bits"]["maximum"],
            qemicore_resource::encoding::MAX_PRECISION_BITS
        );
        assert_eq!(
            bits["precision_policy"],
            qemicore_resource::encoding::FINITE_PRECISION_OMISSION
        );
    }

    /// The resource budget's record says what composes, what does not, and
    /// that the composed term is neither a bound nor calibrated.
    #[test]
    fn the_resource_budget_capability_states_its_basis_term_and_its_refusal() {
        let document = capabilities_document().expect("document");
        let budget = &document["resource_budget"];
        assert_eq!(budget["path"], "resource.budget");
        assert!(budget["total"].as_str().unwrap().starts_with("refused"));
        let basis = &budget["basis_term"];
        assert_eq!(basis["record"], "resource.basis");
        assert_eq!(basis["confidence"], "Heuristic");
        assert_eq!(basis["plus_ha"], 0.0);
        assert_eq!(basis["min_rungs"], 2);
        assert_eq!(basis["changes_cost_or_allocation"], false);
        assert_eq!(basis["calibrated"], false);
        assert_eq!(basis["rigorous_bound"], false);
        assert_eq!(basis["omitted_with_reason"].as_array().unwrap().len(), 4);
        // The request it names is the one the executor composes for, and the
        // three reasons it gives are the three omissions the executor names.
        assert_eq!(
            crate::execute::resource_basis_omission(true, true, false),
            None
        );
        let reasons: Vec<_> = [
            (false, true, false),
            (true, false, false),
            (true, true, true),
        ]
        .into_iter()
        .map(|(l, c, e)| crate::execute::resource_basis_omission(l, c, e).expect("omission"))
        .collect();
        for text in &reasons {
            assert!(text.starts_with(qemicore_resource::budget::BASIS_OMISSION_PREFIX));
        }
        assert!(reasons[0] != reasons[1] && reasons[1] != reasons[2] && reasons[0] != reasons[2]);
        // The enclosed diagnostic's reason is the one given whatever the basis.
        assert_eq!(
            crate::execute::resource_basis_omission(false, false, true),
            Some(reasons[2])
        );
        assert!(
            document["resource_encoding"]["energy_budget"]["terms"]
                .as_array()
                .unwrap()
                .iter()
                .any(|t| t == "basis incompleteness when a correlated ladder ran")
        );
    }
}
