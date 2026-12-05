//! `qemicore plan`: what a request would run, before it runs.
//!
//! An agent — or a person — deciding whether to submit a job needs three
//! things a run also produces but only after the fact: the identity the job
//! will carry, the level the contract chose and why, and whether the
//! calculation fits the machine. This module answers them from the same code
//! the executor dispatches on: the resolver settles the spec and the contract,
//! the executor's own flavour and level functions name the calculation, the
//! basis library counts the functions, and the memory need follows from the
//! Fock build the spec asked for. The identity is the run's identity — the
//! test holds the two equal — so a plan is a promise the run keeps.
//!
//! It also estimates time, with the accuracy contract's cost model: one
//! single-point energy at the resolved level, a fixed reference-machine
//! heuristic rather than a runtime bound. Unmeasured combinations explicitly
//! report that no prediction is available.

use qemicore_basis::BasisSet;
use qemicore_common::schema::job::JobSpec;
pub use qemicore_common::schema::plan::{
    BasisNeed, CostEstimate, MemoryNeed, PLAN_SCHEMA, PlanDocument,
};
use qemicore_common::schema::result::PlanInfo;
use qemicore_common::{QError, Result};
use qemicore_scf::driver::FockBuild;

use crate::execute::{
    Flavour, contract_info, correlated_label, level_basis, plan_level, select_functional,
};
use crate::settings::largest_rung;

/// Plan with caller-controlled cancellation and admission.
/// Native periodic parsing/work planning checks the supplied context throughout;
/// the legacy molecular planner checks it before and after its existing path.
///
/// # Errors
/// Propagates the same refusals as [`plan`], plus caller cancellation.
pub fn plan_with_ctx(ctx: &qemicore_common::ctx::Ctx, spec: &JobSpec) -> Result<PlanDocument> {
    use crate::planner::{Deterministic, PlanningRequest, WorkflowPlanner};
    Deterministic::default().plan(ctx, &PlanningRequest { spec })
}

/// The deterministic planner: the body of [`plan_with_ctx`], and the
/// default `WorkflowPlanner` every plan is made by.
pub(crate) fn deterministic(
    ctx: &qemicore_common::ctx::Ctx,
    spec: &JobSpec,
) -> Result<PlanDocument> {
    ctx.check_cancelled()?;
    // A job leaving the basis set to the engine is planned as the job naming
    // the set the run would choose.
    if let Some(chosen) = crate::basis_auto::resolved(ctx, spec)? {
        return deterministic(ctx, &chosen);
    }
    crate::providers::validate_request(spec)?;
    let spec = &*crate::providers::normalized(spec);
    crate::mp2_variants::validate_request(spec)?;
    crate::double_hybrid::validate_request(spec)?;
    crate::density_corrected::validate_request(spec)?;
    crate::mcpdft::validate_request(spec)?;
    crate::resource_scheme::validate_request(spec)?;
    crate::resource_symmetry_shift::validate_request(spec)?;
    engine_doors(spec)?;
    // A coupled-cluster job asking for a property these routes compute is
    // refused by coupled cluster's door, in its own words; every other
    // door keeps its order.
    if crate::spectroscopy::requested(spec).is_some()
        || crate::post_reference::route(spec).is_some()
    {
        crate::coupled_cluster::validate_request(spec)?;
    }
    crate::spectroscopy::validate_request(spec)?;
    if crate::spectroscopy::requested(spec).is_some() {
        return crate::spectroscopy::plan(ctx, spec);
    }
    crate::post_reference::validate_request(spec)?;
    if crate::post_reference::route(spec).is_some() {
        return crate::post_reference::plan(ctx, spec);
    }
    if crate::fragmentation::requested(spec) {
        return crate::fragmentation::plan(ctx, spec, ctx.memory().limit());
    }
    // A learned rung is consulted first, and the job that would run planned.
    if crate::learned_rung::requested(spec) {
        return crate::learned_rung::plan(ctx, spec);
    }
    crate::periodic::plane_wave::validate_request(spec)?;
    crate::excitations::validate_request(spec)?;
    crate::field_dipole::validate_request(spec)?;
    crate::coupled_cluster::validate_request(spec)?;
    crate::numerical_derivatives::validate_request(spec)?;
    crate::multireference::validate_request(spec)?;
    crate::mean_field::validate_request(spec)?;
    reference_doors(spec)?;
    crate::fchk_export::validate_request(spec)?;
    crate::environment::validate_request(spec)?;
    crate::dispersion::validate_request(spec)?;
    crate::answers::validate_request(spec)?;
    crate::lattice_model::validate_request(spec)?;
    crate::anharmonic::validate_request(spec)?;
    crate::hessian_controls::validate_request(spec)?;
    crate::thermo_extended::validate_request(spec)?;
    crate::force_cost::validate_request(spec)?;
    crate::periodic::plane_wave::refuse_cell_properties(spec)?;
    if crate::answers::requested(spec).is_some() {
        return crate::answers::plan(ctx, spec);
    }
    if crate::lattice_model::requested(spec).is_some() {
        return crate::lattice_model::plan(ctx, spec);
    }
    crate::split_calibration::validate_request(spec)?;
    crate::resource_active_bound::resolve(spec)?;
    crate::isotope_spectrum::validate_request(spec)?;
    crate::rotor_jobs::validate_request(spec)?;
    if crate::interaction::requested(spec) {
        return crate::interaction::plan(ctx, spec);
    }
    let result = if crate::periodic::requested(spec) {
        crate::periodic::plan(ctx, spec)
    } else if crate::ecp::requested(spec) {
        crate::ecp::plan(ctx, spec)
    } else if crate::x2c::requested(spec) {
        crate::x2c::plan(ctx, spec)
    } else {
        molecular_plan(ctx, spec, ctx.memory().limit())
    }?;
    ctx.check_cancelled()?;
    Ok(result)
}

/// Plan a request against a memory ceiling in bytes.
/// Use [`plan_with_ctx`] for caller-controlled cancellation of periodic planning.
///
/// # Errors
/// Every refusal the resolver or the executor's preamble would give — an
/// unknown setting, an unsupported method or flavour, a molecule that does
/// not parse, a basis that is not vendored — is given here, unchanged, so a
/// plan that succeeds is one the run will not refuse at the door. What only
/// the SCF can refuse stays the run's to refuse: a request with more
/// electrons of one spin than its basis has functions is planned, and the
/// orthogonalizer turns it away.
pub fn plan(spec: &JobSpec, memory_limit: u64) -> Result<PlanDocument> {
    // A job leaving the basis set to the engine is planned as the job naming
    // the set the run would choose.
    match crate::basis_auto::resolved(
        &qemicore_common::ctx::Ctx::new().with_memory_limit(memory_limit),
        spec,
    )? {
        Some(chosen) => plan_named(&chosen, memory_limit),
        None => plan_named(spec, memory_limit),
    }
}

/// The plan's rationale: [`crate::execute::rationale_of`] on the resolved job.
fn rationale(
    resolved: &crate::settings::Resolved,
    method: &str,
    closed_shell: bool,
) -> Result<String> {
    crate::execute::rationale_of(
        &resolved.spec,
        resolved.contract.as_ref(),
        method,
        closed_shell,
    )
}

/// The doors of a named reference: a restricted open-shell Kohn-Sham job
/// and a correlated job on the UHF determinant of a closed shell.
fn reference_doors(spec: &JobSpec) -> Result<()> {
    crate::roks::validate_request(spec)?;
    crate::reference::validate_request(spec)
}

/// [`plan`] of a job that names its basis set.
fn plan_named(spec: &JobSpec, memory_limit: u64) -> Result<PlanDocument> {
    crate::providers::validate_request(spec)?;
    let spec = &*crate::providers::normalized(spec);
    crate::mp2_variants::validate_request(spec)?;
    crate::double_hybrid::validate_request(spec)?;
    crate::density_corrected::validate_request(spec)?;
    crate::mcpdft::validate_request(spec)?;
    crate::resource_scheme::validate_request(spec)?;
    crate::resource_symmetry_shift::validate_request(spec)?;
    engine_doors(spec)?;
    // A coupled-cluster job asking for a property these routes compute is
    // refused by coupled cluster's door, in its own words; every other
    // door keeps its order.
    if crate::spectroscopy::requested(spec).is_some()
        || crate::post_reference::route(spec).is_some()
    {
        crate::coupled_cluster::validate_request(spec)?;
    }
    crate::spectroscopy::validate_request(spec)?;
    if crate::spectroscopy::requested(spec).is_some() {
        return crate::spectroscopy::plan(
            &qemicore_common::ctx::Ctx::new().with_memory_limit(memory_limit),
            spec,
        );
    }
    crate::post_reference::validate_request(spec)?;
    if crate::post_reference::route(spec).is_some() {
        return crate::post_reference::plan(
            &qemicore_common::ctx::Ctx::new().with_memory_limit(memory_limit),
            spec,
        );
    }
    if crate::learned_rung::requested(spec) {
        return crate::learned_rung::plan(
            &qemicore_common::ctx::Ctx::new().with_memory_limit(memory_limit),
            spec,
        );
    }
    if crate::fragmentation::requested(spec) {
        return crate::fragmentation::plan(
            &qemicore_common::ctx::Ctx::new().with_memory_limit(memory_limit),
            spec,
            memory_limit,
        );
    }
    crate::periodic::plane_wave::validate_request(spec)?;
    crate::excitations::validate_request(spec)?;
    crate::field_dipole::validate_request(spec)?;
    crate::coupled_cluster::validate_request(spec)?;
    crate::numerical_derivatives::validate_request(spec)?;
    crate::multireference::validate_request(spec)?;
    crate::mean_field::validate_request(spec)?;
    reference_doors(spec)?;
    crate::fchk_export::validate_request(spec)?;
    crate::environment::validate_request(spec)?;
    crate::dispersion::validate_request(spec)?;
    crate::answers::validate_request(spec)?;
    crate::lattice_model::validate_request(spec)?;
    crate::anharmonic::validate_request(spec)?;
    crate::hessian_controls::validate_request(spec)?;
    crate::thermo_extended::validate_request(spec)?;
    crate::force_cost::validate_request(spec)?;
    crate::periodic::plane_wave::refuse_cell_properties(spec)?;
    if crate::answers::requested(spec).is_some() {
        return crate::answers::plan(
            &qemicore_common::ctx::Ctx::new().with_memory_limit(memory_limit),
            spec,
        );
    }
    if crate::lattice_model::requested(spec).is_some() {
        return crate::lattice_model::plan(
            &qemicore_common::ctx::Ctx::new().with_memory_limit(memory_limit),
            spec,
        );
    }
    crate::split_calibration::validate_request(spec)?;
    crate::resource_active_bound::resolve(spec)?;
    crate::isotope_spectrum::validate_request(spec)?;
    crate::rotor_jobs::validate_request(spec)?;
    if crate::interaction::requested(spec) {
        return crate::interaction::plan(
            &qemicore_common::ctx::Ctx::new().with_memory_limit(memory_limit),
            spec,
        );
    }
    if crate::x2c::requested(spec) && !crate::periodic::requested(spec) {
        return crate::x2c::plan(
            &qemicore_common::ctx::Ctx::new().with_memory_limit(memory_limit),
            spec,
        );
    }
    if crate::periodic::requested(spec) {
        return crate::periodic::plan(
            &qemicore_common::ctx::Ctx::new().with_memory_limit(memory_limit),
            spec,
        );
    }
    if crate::ecp::requested(spec) {
        return crate::ecp::plan(
            &qemicore_common::ctx::Ctx::new().with_memory_limit(memory_limit),
            spec,
        );
    }
    molecular_plan(&qemicore_common::ctx::Ctx::new(), spec, memory_limit)
}

fn molecular_plan(
    ctx: &qemicore_common::ctx::Ctx,
    spec: &JobSpec,
    memory_limit: u64,
) -> Result<PlanDocument> {
    let resolved = crate::settings::resolve(spec)?;
    let run_id = resolved.spec.content_hash()?.short();
    let canonical = &resolved.spec;

    let mol = crate::settings::molecule_of(canonical)?;
    let occ = mol.occupation()?;
    let method = canonical.method.method.to_ascii_uppercase();
    let flavour = crate::execute::flavour_of(canonical, &occ)?;
    // MP2, a named variant of it, or a double hybrid's perturbative term.
    let wants_correlation = crate::mp2_variants::job_is_second_order(canonical);
    let functional = select_functional(canonical, &mut Vec::new())?;

    let basis = BasisSet::build(&largest_rung(&canonical.method.basis), &mol)?;
    crate::infrared_response::validate_domain(canonical, &mol, &basis)?;
    crate::frequency_response::validate_domain(canonical, &mol, &basis)?;
    let n = basis.n_functions();
    // The executor's cube refusals, from the same function: a plan is not
    // returned for an orbital cube the run would refuse before its SCF.
    crate::cubes::admit_in_basis(&resolved.cubes, flavour.into(), [occ.alpha, occ.beta], n)?;
    let level_basis = level_basis(&canonical.method.basis, &basis.name);
    let level = plan_level(
        crate::density_corrected::level_of(canonical, functional.as_ref()).as_deref(),
        correlated_label(canonical),
        flavour,
        &level_basis,
    );
    let rationale = rationale(&resolved, &method, occ.is_closed_shell())?;

    if crate::internal_optimization::requested(canonical) {
        crate::internal_optimization::validate(ctx, canonical, &mol, &resolved.constraints)?;
    }
    let dense_bytes = (n as u64).pow(4).saturating_mul(8);
    let (fock, auxiliary_functions, fitted_bytes, fitted_peak) =
        fock_memory(ctx, canonical, resolved.scf.fock, &basis, &mol)?;
    let required_bytes = match resolved.scf.fock {
        FockBuild::Dense => dense_storage_bytes(&resolved, n, wants_correlation),
        FockBuild::Direct => 0,
        FockBuild::DensityFitted { .. } => fitted_peak,
    };
    // Final reporting can recover a non-Aufbau occupied projector. Price its
    // additional scratch for all molecular SCF routes, including direct Fock,
    // and the stability analysis of the converged determinant beside it.
    let kohn_sham = functional.is_some();
    let required_bytes = scf_workspace(&resolved, flavour, occ, n, kohn_sham, required_bytes)?;
    let required_bytes = ensemble_memory(ctx, canonical, n, &mol, required_bytes)?;
    let required_bytes = required_bytes.saturating_add(response_workspace(
        ctx,
        &resolved,
        &mol,
        &basis,
        flavour,
        functional.as_ref().map(|(_, f)| f.needs_gradient()),
    )?);
    let required_bytes = required_bytes.saturating_add(population_memory(
        canonical,
        &mol,
        &basis,
        resolved.charge_grid.or(resolved.grid).unwrap_or_default(),
    )?);

    let required_bytes = required_bytes.saturating_add(counterpoise_memory(&resolved)?);
    let required_bytes =
        required_bytes.saturating_add(diagnostic_memory(ctx, &resolved, &mol, &basis)?);
    let required_bytes =
        required_bytes.saturating_add(crate::internal_optimization::workspace_bytes(
            canonical,
            n,
            mol.len(),
            resolved.grid.unwrap_or_default(),
            functional.as_ref().map(|(_, f)| f.needs_gradient()),
        )?);

    // All ordinary results report strict/near electronic symmetry. The same
    // geometry-independent peak also covers strict RRHO detection after motion.
    let required_bytes = required_bytes.saturating_add(
        qemicore_mol::symmetry::electronic_workspace_bytes(mol.len())?,
    );
    let required_bytes = postprocess_memory(ctx, canonical, &mol, required_bytes)?;
    let split = crate::split_calibration::prepare(ctx, canonical)?;
    let required_bytes = required_bytes.saturating_add(split.as_ref().map_or(0, |p| p.peak_bytes));
    let calibration = split.as_ref().map_or_else(
        || calibration(wants_correlation, &mol, &basis),
        |p| p.term.calibration.iter().cloned().collect(),
    );
    Ok(PlanDocument {
        ecp: None,
        x2c: None,
        calibration,
        schema: PLAN_SCHEMA.to_string(),
        run_id,
        formula: mol.formula(),
        spec: canonical.clone(),
        plan: PlanInfo {
            level: environment_level(&resolved, level)?,
            rationale,
            contract: resolved.contract.as_ref().map(contract_info),
        },
        basis: BasisNeed {
            name: basis.name.clone(),
            functions: n,
            auxiliary_functions,
        },
        memory: MemoryNeed {
            fock: fock.to_string(),
            dense_bytes,
            fitted_bytes,
            required_bytes,
            ceiling_bytes: memory_limit,
            fits: required_bytes <= memory_limit,
            dense_fits: dense_bytes <= memory_limit,
        },
        cost: job_cost(ctx, &resolved, &mol, n, occ)?,
    })
}

/// What a job needs with its focal-point composite counted: the MP2 part
/// runs after the coupled-cluster one, not beside it, so the job needs the
/// larger of the two plans. `required` for every other job.
fn focal_point_memory(
    ctx: &qemicore_common::ctx::Ctx,
    spec: &JobSpec,
    required: u64,
) -> Result<u64> {
    Ok(match crate::focal_point::low_level_spec(spec) {
        Some(low) => required.max(plan_with_ctx(ctx, &low)?.memory.required_bytes),
        None => required,
    })
}

/// The coupled-cluster stage's own reservation, beside the dense integrals
/// the SCF keeps for it; nothing for every other method.
///
/// The executor's size refusal is given here first, from the same function
/// and the same count, so a plan is not returned for a basis the run refuses
/// before its SCF.
fn coupled_cluster_memory(
    resolved: &crate::settings::Resolved,
    mol: &qemicore_mol::Molecule,
    functions: usize,
) -> Result<u64> {
    let Some(level) = crate::coupled_cluster::requested(&resolved.spec) else {
        return Ok(0);
    };
    let occupation = mol.occupation()?;
    let occupied =
        crate::coupled_cluster::Occupied::of(&resolved.spec, [occupation.alpha, occupation.beta])?;
    // A factorised route is admitted and priced by its own storage, at the
    // vector counts the route fixes or assumes; the dense one by orbitals.
    let vectors = crate::coupled_cluster::job_vectors(
        &resolved.spec,
        resolved.correlation_auxiliary,
        mol,
        functions,
    )?;
    let fno = crate::coupled_cluster::fno_controls(&resolved.spec)?;
    crate::coupled_cluster::admit_size(
        level,
        resolved.pno.as_ref(),
        fno,
        functions,
        occupied,
        resolved.frozen_core,
        vectors.map(|count| count.admitted),
    )?;
    let stage = crate::coupled_cluster::workspace_bytes(
        level,
        resolved.pno.as_ref(),
        fno,
        functions,
        occupied,
        resolved.frozen_core,
        vectors.map(|count| count.planned),
    )?;
    // The differential-overlap criterion's grid and basis values, held
    // through the method's call.
    let grid =
        crate::coupled_cluster::criterion_grid_bytes(level, resolved.pno.as_ref(), mol, functions)?;
    stage.checked_add(grid).ok_or_else(|| QError::InvalidInput {
        field: "plan.memory".into(),
        message: "coupled-cluster workspace overflow".into(),
    })
}

/// The excited-state stage's own reservation beyond the ground state's;
/// nothing for every other job.
///
/// The executor's size refusals are given here first, from the same function
/// and the same counts, so a plan is not returned for a job the run refuses
/// before its SCF.
fn excitation_memory(
    resolved: &crate::settings::Resolved,
    mol: &qemicore_mol::Molecule,
    functions: usize,
    ground_state_bytes: u64,
) -> Result<u64> {
    let Some(controls) = resolved.excitations.as_ref() else {
        return Ok(0);
    };
    // A factorised EOM-CCSD job is priced at the vector count its CCSD
    // ground state is.
    let vectors = crate::coupled_cluster::job_vectors(
        &resolved.spec,
        resolved.correlation_auxiliary,
        mol,
        functions,
    )?;
    crate::excitations::workspace_bytes(
        controls,
        functions,
        mol.occupation()?.beta,
        resolved.frozen_core,
        ground_state_bytes,
        vectors.map(|count| count.planned),
    )
}

/// The shape a multireference job will run in, when the request fixes it,
/// with the method and its controls; `None` for every other job.
fn multireference_shape(
    resolved: &crate::settings::Resolved,
    functions: usize,
    occupation: qemicore_mol::Occupation,
) -> Result<
    Option<(
        crate::multireference::Method,
        crate::multireference::Controls,
        Option<crate::multireference::Shape>,
    )>,
> {
    let (Some(method), Some(controls)) = (
        crate::multireference::requested(&resolved.spec),
        resolved.multireference.clone(),
    ) else {
        return Ok(None);
    };
    let shape = crate::multireference::planned_shape(
        resolved.active_space.as_ref(),
        functions,
        occupation,
        resolved.frozen_core,
    )?;
    Ok(Some((method, controls, shape)))
}

/// The multireference stage's own reservation, beside the dense integrals
/// the SCF keeps for it; nothing for every other method.
///
/// The executor's size refusals are given here first, from the same function
/// and the same counts, so a plan is not returned for a job the run refuses
/// before its SCF.
fn multireference_memory(
    resolved: &crate::settings::Resolved,
    mol: &qemicore_mol::Molecule,
    functions: usize,
) -> Result<u64> {
    let Some((method, controls, shape)) =
        multireference_shape(resolved, functions, mol.occupation()?)?
    else {
        return Ok(0);
    };
    // A factorised route is admitted and priced by its own storage, at the
    // vector counts the route fixes or assumes; the dense one by orbitals.
    let vectors = crate::multireference::job_vectors(&resolved.spec, mol, functions)?;
    crate::multireference::admit_size(
        method,
        &controls,
        shape.as_ref(),
        functions,
        resolved.frozen_core,
        vectors.map(|count| count.admitted),
    )?;
    crate::multireference::workspace_bytes(
        method,
        &controls,
        shape.as_ref(),
        functions,
        resolved.frozen_core,
        vectors.map(|count| count.planned),
    )
}

/// The level label with the environment and the dispersion correction, when
/// the job names either, in its method part.
fn environment_level(resolved: &crate::settings::Resolved, level: String) -> Result<String> {
    Ok(crate::dispersion::level(
        crate::dispersion::resolve(&resolved.spec)?.as_ref(),
        crate::environment::level(resolved.environment.as_ref(), level),
    ))
}

/// The time estimate: an explicit unknown for coupled cluster and for the
/// multireference methods, which are never priced as the Hartree-Fock single
/// point underneath them, and for a job in an environment, which runs more
/// than the one field that model prices; the molecular cost model's answer
/// for everything else.
fn job_cost(
    ctx: &qemicore_common::ctx::Ctx,
    resolved: &crate::settings::Resolved,
    mol: &qemicore_mol::Molecule,
    functions: usize,
    occupation: qemicore_mol::Occupation,
) -> Result<CostEstimate> {
    // A numerical correlated derivative is its single point times the
    // energies the stencil evaluates.
    single_point_cost(ctx, resolved, mol, functions, occupation)
        .map(|cost| crate::numerical_derivatives::price(&resolved.spec, mol.len(), cost))
        .map(|cost| crate::field_dipole::price(&resolved.spec, cost))
}

fn single_point_cost(
    ctx: &qemicore_common::ctx::Ctx,
    resolved: &crate::settings::Resolved,
    mol: &qemicore_mol::Molecule,
    functions: usize,
    occupation: qemicore_mol::Occupation,
) -> Result<CostEstimate> {
    if let Some(environment) = resolved.environment.as_ref() {
        return Ok(CostEstimate::NotYet {
            not_yet: crate::environment::cost_unknown(
                ctx,
                environment,
                mol,
                functions,
                &resolved.spec.task.prop,
            )? + &crate::cosmosac::cost_text(&resolved.spec),
        });
    }
    if let Some(controls) = resolved.anharmonic.as_ref() {
        return Ok(CostEstimate::NotYet {
            not_yet: crate::anharmonic::cost_unknown(
                crate::anharmonic::admit_geometry(mol)?,
                mol.atoms.len(),
                controls.four_mode_quartic,
            ) + &crate::anharmonic::cost_note(controls, mol.atoms.len()),
        });
    }
    if let Some(not_yet) = crate::mean_field::cost_unknown(&resolved.spec, mol.len(), functions) {
        return Ok(CostEstimate::NotYet { not_yet });
    }
    if let Some((method, controls, shape)) = multireference_shape(resolved, functions, occupation)?
    {
        return Ok(CostEstimate::NotYet {
            not_yet: crate::multireference::cost_unknown(
                method,
                shape.as_ref(),
                functions,
                crate::multireference::job_vectors(&resolved.spec, mol, functions)?
                    .map(|vectors| (crate::multireference::route(&resolved.spec), vectors)),
                controls.casscf.ci,
            ),
        });
    }
    if let Some(controls) = resolved.excitations.as_ref() {
        return Ok(CostEstimate::NotYet {
            not_yet: crate::excitations::cost_unknown(
                controls,
                functions,
                occupation.beta,
                resolved.frozen_core,
            ),
        });
    }
    Ok(match crate::coupled_cluster::requested(&resolved.spec) {
        Some(level) => CostEstimate::NotYet {
            not_yet: crate::coupled_cluster::cost_on_reference(
                &resolved.spec,
                crate::coupled_cluster::cost_unknown(
                    level,
                    crate::coupled_cluster::route(&resolved.spec),
                    resolved.pno.as_ref(),
                    crate::coupled_cluster::fno_controls(&resolved.spec)?,
                    functions,
                    crate::coupled_cluster::Occupied::of(
                        &resolved.spec,
                        [occupation.alpha, occupation.beta],
                    )?,
                    resolved.frozen_core,
                    crate::coupled_cluster::job_vectors(
                        &resolved.spec,
                        resolved.correlation_auxiliary,
                        mol,
                        functions,
                    )?,
                ),
            ),
        },
        None => molecular_cost(&resolved.spec),
    })
}

/// The bytes the exact integrals of a `dense` build occupy, for
/// `required_bytes` (`dense_bytes` stays the full array's size, which is what
/// `dense_fits` answers for).
///
/// The SCF driver holds them in the native engine's 8-fold packed storage
/// (`n⁴/8` doubles) and drops them when it returns, unless the job keeps them
/// for a consumer: the executor's `needs_dense` (correlation over exact
/// integrals, coupled cluster or multireference on the dense route, a Cholesky
/// factorization, a resource estimate, dynamics). A kept array may be read
/// whole, which unpacks the full `n⁴` beside the packed values, so every job
/// other than a plain mean-field energy keeps the `n⁴` quote it always had.
/// A plain mean-field energy is a Hartree-Fock or Kohn-Sham single point
/// with none of those consumers and no response: its quote is the packed
/// array, which is what it allocates.
fn dense_storage_bytes(
    resolved: &crate::settings::Resolved,
    n: usize,
    wants_correlation: bool,
) -> u64 {
    let spec = &resolved.spec;
    let mean_field_energy = spec.task.prop == "energy"
        && !wants_correlation
        && crate::coupled_cluster::requested(spec).is_none()
        && !crate::multireference::is_requested(spec)
        && resolved.cholesky.is_none()
        && !crate::excitations::is_response(spec);
    let full = (n as u64).pow(4).saturating_mul(8);
    if !mean_field_energy {
        return full;
    }
    qemicore_ints::packed::packed_len(n).map_or(full, |len| (len as u64).saturating_mul(8))
}

/// `base` and what the SCF holds beyond its integrals: the final orbital
/// frame's scratch and, when the run analyses stability, that analysis.
///
/// The analysis is priced from the function the drivers admit it with
/// ([`qemicore_scf::stability::analysis_bytes`]): the largest rotation class
/// the request has examined, its operator and its solve's vectors. The
/// occupations are the electron counts, which no followed instability
/// changes; the orbital count is taken as the basis functions, which no
/// overlap rank exceeds. A Kohn-Sham reference (`kohn_sham`, the selected
/// functional the drivers decline the analysis on) is not analysed, and a job
/// with the analysis off holds none of it.
///
/// Neither does a request with more electrons of one spin than its basis has
/// functions. It has no determinant to analyse and no SCF to run: the
/// orthogonalizer refuses it, with the analysis on or off, and that refusal
/// is the run's to give. Its plan is the one it has with the analysis off.
pub(crate) fn scf_workspace(
    resolved: &crate::settings::Resolved,
    flavour: Flavour,
    occupation: qemicore_mol::Occupation,
    functions: usize,
    kohn_sham: bool,
    base: u64,
) -> Result<u64> {
    use qemicore_scf::stability::{Determinant, StabilityMode, analysis_bytes};
    // What a functional with a grid floor, a range-separated hybrid or
    // seminumerical exchange holds beyond the native route's own figure;
    // nothing for every other job.
    let base = base.saturating_add(crate::mean_field::plan_bytes(
        &resolved.spec,
        crate::settings::molecule_of(&resolved.spec)?.len(),
        functions,
        resolved.grid,
        resolved.scf.fock,
    )?);
    let frame = qemicore_scf::driver::final_orbital_workspace_bytes(functions)?;
    let settings = resolved.scf.stability;
    let (alpha, beta) = (occupation.alpha, occupation.beta);
    let analysed =
        !kohn_sham && settings.mode != StabilityMode::Off && alpha.max(beta) <= functions;
    if !analysed {
        return Ok(base.saturating_add(frame));
    }
    let determinant = match flavour {
        Flavour::Rhf => Determinant::Restricted { occupied: alpha },
        Flavour::Uhf => Determinant::Unrestricted { alpha, beta },
        Flavour::Rohf => Determinant::RestrictedOpen { alpha, beta },
    };
    analysis_bytes(functions, functions, determinant, settings.classes)
        .and_then(|bytes| bytes.checked_add(frame))
        .map(|bytes| base.saturating_add(bytes))
        .ok_or_else(|| QError::InvalidInput {
            field: "plan.memory".into(),
            message: "stability analysis workspace overflow".into(),
        })
}

fn postprocess_memory(
    ctx: &qemicore_common::ctx::Ctx,
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    base: u64,
) -> Result<u64> {
    let base = focal_point_memory(ctx, spec, base)?;
    let base = crate::raman_intensity::add_workspace(spec, mol.len(), base)?;
    let base = crate::isotopes::add_workspace(spec, mol.len(), base)?;
    let base = crate::isotope_spectrum::add_workspace(spec, mol, base)?;
    crate::rotor_jobs::add_workspace(ctx, spec, mol, base)
}

/// The doors of three opt-in engine members, each a positive list of its
/// own, in the order every entry point applies them: a generated auxiliary
/// set, the grid scheme, and distributed workers.
fn engine_doors(spec: &JobSpec) -> Result<()> {
    crate::auto_auxiliary::validate_request(spec)?;
    crate::grid_scheme::validate_request(spec)?;
    crate::eri_kernel::validate_request(spec)?;
    crate::distributed::validate_request(spec)
}

fn fock_memory(
    ctx: &qemicore_common::ctx::Ctx,
    spec: &JobSpec,
    fock: FockBuild,
    basis: &BasisSet,
    mol: &qemicore_mol::Molecule,
) -> Result<(&'static str, Option<usize>, Option<u64>, u64)> {
    let functions = basis.n_functions();
    // A split-Coulomb job holds a factor of the metric and never the fitted
    // tensor: its figure is the handle's, as the method counts it.
    let split = matches!(
        crate::mean_field::controls(spec)?,
        Some(
            crate::mean_field::Route::SplitCoulomb
                | crate::mean_field::Route::Rijcosx { split: true, .. }
        )
    );
    Ok(match fock {
        FockBuild::Dense => ("dense", None, None, 0),
        FockBuild::Direct => ("direct", None, None, 0),
        FockBuild::DensityFitted { auxiliary } => {
            let aux = qemicore_ints::autoaux::fitting_basis(ctx, mol, basis, auxiliary)?;
            let naux = aux.n_functions();
            let (tensor, peak) = if split {
                crate::mean_field::split_storage(functions, naux)
            } else {
                fitted_storage(functions, naux)
            };
            ("df", Some(naux), Some(tensor), peak)
        }
    })
}

/// What a density-fitted Fock build holds for `functions` basis functions
/// over `naux` auxiliary ones: the tensor, and the route's peak.
///
/// The SCF driver holds the fitted tensor in triangular pair storage
/// (`naux · n(n+1)/2` doubles, `qemicore_ints::df::fit_packed`) and never the
/// square one. The peak is the larger of the fit's own (the tensor, two slabs
/// of integrals and the metric's copies, `df::fit_packed_peak_bytes`) and the
/// tensor beside the largest build's scratch: the exchange of a full-rank
/// indefinite density, or the general exchange of a stability or response
/// product, each a slab of the auxiliary index at a time. Priced at every
/// auxiliary function the basis offers; the fit may retain fewer.
fn fitted_storage(functions: usize, naux: usize) -> (u64, u64) {
    use qemicore_ints::{df, rij};
    let tensor = df::packed_bytes(functions, naux);
    let build = rij::exchange_scratch_bytes(functions, functions, true)
        .max(rij::exchange_general_scratch_bytes(functions));
    let peak = df::fit_packed_peak_bytes(functions, naux).max(tensor.saturating_add(build));
    (tensor, peak)
}

fn response_workspace(
    ctx: &qemicore_common::ctx::Ctx,
    resolved: &crate::settings::Resolved,
    mol: &qemicore_mol::Molecule,
    basis: &BasisSet,
    flavour: Flavour,
    gradients: Option<bool>,
) -> Result<u64> {
    let functions = basis.n_functions();
    let atoms = mol.len();
    let infrared = if crate::frequency_response::requested(&resolved.spec) {
        crate::frequency_response::workspace_bytes(&resolved.spec, functions, atoms)?
    } else if crate::infrared_response::requested(&resolved.spec) {
        crate::infrared_response::workspace_bytes(&resolved.spec, functions)?
    } else {
        0
    };
    let infrared = infrared.saturating_add(crate::rohf_gradient::workspace_bytes(
        ctx,
        &resolved.spec,
        mol,
        basis,
    )?);
    if crate::open_response::raman_requested(&resolved.spec) {
        return Ok(infrared + crate::open_response::raman_workspace(functions, atoms)?);
    }
    let raman = crate::ks_response::raman_requested(&resolved.spec);
    if !resolved.analytic_response && !raman {
        return reference_workspace(ctx, resolved, mol, basis, gradients, infrared);
    }
    if let Some(gradients) = gradients {
        let grid = resolved.grid.unwrap_or_default();
        let memory = crate::ks_response::memory(functions, atoms, grid, gradients)?;
        if raman {
            // The Hessian the modes come from differences analytic gradients.
            let displaced = crate::ks_response::displaced_gradient_bytes(
                ctx,
                &resolved.spec,
                basis,
                mol,
                grid,
                gradients,
            )?;
            Ok(infrared + memory.raman_total_beside(atoms, displaced)?)
        } else {
            Ok(infrared + memory.total()?)
        }
    } else if flavour != Flavour::Rhf {
        Ok(infrared + crate::open_response::workspace_bytes(functions)?)
    } else {
        Ok(infrared)
    }
}

/// A Kohn-Sham reference with no response stage of its own, added to `base`.
///
/// The basis table and the SCF quadrature are alive beside the stored
/// integrals, so they add to the rest of the plan, and so do the derivative
/// tables of a job that takes analytic gradients
/// (`ks_response::plain_bytes`). Three families carry a quote of their own
/// and add only what it lacks. An analytic frequency quote holds its primary
/// reference and builds no displaced one. An analytic infrared quote holds
/// its primary reference too, and its Hessian differences analytic gradients
/// on displaced references beside everything that quote retains, so one
/// displaced geometry is added whole. An internal-coordinate optimization's
/// allowance (`internal_optimization::workspace_bytes`) holds a table on the
/// unpruned point bound with more per point than one quadrature's terms; a
/// geometry's gradient can hold more than that, and the excess is added.
///
/// A linear-response excitation job is priced at what it holds instead of a
/// reference's table: the quadrature's block scratch, or the kernel
/// response's, whichever is larger. Its SCF builds no table and neither does
/// its solve (2026-12-02). A single point on the ordinary contribution is
/// priced the same way, at one evaluation's block scratch (`scf_alone`,
/// 2026-12-03): caffeine in def2-SVP was quoted 2.49 GB and held 0.47, and
/// four of them 65 GB, which no workstation was then allowed to try. The
/// table the remaining single-reference jobs are priced with — finite-field
/// properties, finite-difference derivatives, the routes of the
/// range-separated and nonlocal functionals — is an over-quote for those
/// that build none, left as it was.
fn reference_workspace(
    ctx: &qemicore_common::ctx::Ctx,
    resolved: &crate::settings::Resolved,
    mol: &qemicore_mol::Molecule,
    basis: &BasisSet,
    gradients: Option<bool>,
    base: u64,
) -> Result<u64> {
    let spec = &resolved.spec;
    let Some(gradients) = gradients.filter(|_| !crate::frequency_response::requested(spec)) else {
        return Ok(base);
    };
    let grid = resolved.grid.unwrap_or_default();
    let bytes = if crate::infrared_response::requested(spec) {
        crate::ks_response::displaced_gradient_bytes(ctx, spec, basis, mol, grid, gradients)?
    } else if crate::internal_optimization::requested(spec) {
        let allowance =
            crate::ks_response::memory(basis.n_functions(), mol.len(), grid, gradients)?.persistent;
        crate::ks_response::displaced_gradient_bytes(ctx, spec, basis, mol, grid, gradients)?
            .saturating_sub(allowance)
    } else if crate::grid_scheme::requested(spec) {
        // A single point on the Lebedev scheme: one reference, on the points
        // that scheme's builder visits.
        qemicore_dft::xc::reference_workspace_bytes(
            ctx,
            basis,
            grid.pruned_points_under(qemicore_dft::grid::GridScheme::Lebedev, mol)?,
            gradients,
        )?
    } else if crate::excitations::is_response(spec) {
        // A linear-response job: its SCF and every product of its solve run
        // the blocked quadrature, which holds a block's scratch and builds
        // no table of basis values. One evaluation or one kernel response is
        // alive at a time; the larger is the stage.
        qemicore_dft::xc::scf_workspace_bytes(basis, true, gradients)?.max(
            qemicore_dft::xc::response_workspace_bytes(basis, true, gradients)?,
        )
    } else if let Some(kinetic) = scf_alone(spec)? {
        // A single point: its reference runs the blocked quadrature of its
        // SCF and of the electron count after it, and nothing that samples a
        // table of basis values. One evaluation's block scratch is the stage.
        if kinetic {
            qemicore_dft::xc::scf_workspace_bytes_with_kinetic(basis, true)?
        } else {
            qemicore_dft::xc::scf_workspace_bytes(basis, true, gradients)?
        }
    } else {
        crate::ks_response::plain_bytes(ctx, spec, basis, mol, grid, gradients)?
    };
    bytes.checked_add(base).ok_or_else(|| QError::InvalidInput {
        field: "plan.memory".into(),
        message: "Kohn-Sham reference workspace overflow".into(),
    })
}

/// Whether a Kohn-Sham job's reference does nothing but converge its field:
/// a single point on the ordinary contribution. `Some(kinetic)` then, with
/// whether the functional reads the kinetic-energy density (whose quadrature
/// reserves a little more a block).
///
/// A functional with range separation or nonlocal correlation runs on a
/// route of its own, which builds grids and tables this does not describe,
/// and every property but the energy may sample the basis after the SCF
/// (the London response does, on the whole grid): those keep the reference
/// quote they had.
fn scf_alone(spec: &JobSpec) -> Result<Option<bool>> {
    if spec.task.prop != "energy" {
        return Ok(None);
    }
    Ok(crate::execute::select_functional(spec, &mut Vec::new())?
        .filter(|(_, f)| f.range_separation().is_none() && f.nonlocal_correlation().is_none())
        .map(|(_, f)| f.needs_kinetic()))
}

fn population_memory(
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    basis: &BasisSet,
    grid: qemicore_dft::grid::GridSettings,
) -> Result<u64> {
    let ctx = qemicore_common::ctx::Ctx::new();
    let partition = if let Some(settings) = spec.task.bader {
        crate::bader::reference_bytes(basis.n_functions())?.saturating_add(
            crate::bader::owned::workspace_bytes(
                &ctx,
                mol,
                basis.n_functions(),
                settings,
                spec.task.bader_convergence,
            )?
            .saturating_add(crate::bader::owned::output_bytes(
                mol.len(),
                spec.task.bader_convergence.map_or(0, |c| c.max_rounds),
            )?),
        )
    } else if matches!(spec.task.charges.as_deref(), Some("hirshfeld" | "cm5")) {
        match crate::hirshfeld::owned::workspace_bytes(
            &ctx,
            mol,
            basis,
            grid,
            spec.task.charges.as_deref() == Some("cm5"),
        ) {
            Ok(bytes) => bytes.saturating_add(crate::hirshfeld::owned::output_bytes(mol.len())?),
            Err(error @ (QError::Cancelled { .. } | QError::MemoryExceeded { .. })) => {
                return Err(error);
            }
            // Scientific unavailability stays an optional diagnostic. The
            // native producer refuses unsupported inputs before numerical work.
            Err(_) => 0,
        }
    } else if crate::becke::requested(spec) {
        crate::becke::owned::workspace_bytes(mol.len(), basis.n_functions(), grid)?
            .saturating_add(crate::becke::owned::output_bytes(mol.len())?)
    } else if spec.task.hirshfeld_i.is_some() {
        crate::hirshfeld_i::owned::workspace_bytes(&ctx, mol, basis, grid)?.saturating_add(
            crate::hirshfeld_i::owned::output_bytes(mol.len(), basis.name.len())?,
        )
    } else {
        0
    };
    let ordinary = crate::execute::population::workspace_bytes(
        &ctx,
        mol,
        basis,
        spec.task.multipoles.as_ref(),
        spec.task.bond_orders,
        match spec
            .task
            .charges
            .as_deref()
            .map(crate::settings::ChargeScheme::parse)
            .transpose()?
        {
            Some(crate::settings::ChargeScheme::Esp(scheme)) => Some(scheme),
            _ => None,
        },
        matches!(
            spec.task.prop.as_str(),
            "optimize" | "saddle" | "irc" | "neb"
        ),
    )?;
    let resp = if crate::resp::owned::requested(&spec.task) {
        // Ensemble native/SCF work is already covered by ensemble_memory.
        let native = if spec.task.resp_ensemble.is_none() {
            crate::resp::owned::workspace_bytes(&ctx, mol, basis.n_functions(), &spec.task)?
        } else {
            0
        };
        native.saturating_add(2 * crate::resp::owned::OUTPUT_BYTES)
    } else {
        0
    };
    let localized = if spec.task.localize.is_some() {
        crate::localization::workspace_bytes(&ctx, mol, basis)?
    } else {
        0
    };
    let irreps = if spec.task.irreps {
        crate::irreps::ordinary::workspace_bytes(&ctx, mol, basis, grid)?
            .saturating_add(2 * crate::irreps::ordinary::output_bytes(basis.n_functions())?)
    } else {
        0
    };
    Ok(ordinary
        .saturating_add(partition)
        .saturating_add(resp)
        .saturating_add(localized)
        .saturating_add(irreps))
}

fn counterpoise_memory(resolved: &crate::settings::Resolved) -> Result<u64> {
    if resolved.spec.task.counterpoise.is_none() {
        return Ok(0);
    }
    crate::counterpoise::workspace_bytes(&qemicore_common::ctx::Ctx::new(), resolved)
}

fn estimator_memory(resolved: &crate::settings::Resolved) -> u64 {
    if resolved.spec.method.method.eq_ignore_ascii_case("MP2") || resolved.contract.is_some() {
        crate::contract::ESTIMATOR_BYTES
    } else {
        0
    }
}

fn diagnostic_memory(
    ctx: &qemicore_common::ctx::Ctx,
    resolved: &crate::settings::Resolved,
    mol: &qemicore_mol::Molecule,
    basis: &BasisSet,
) -> Result<u64> {
    let n = basis.n_functions();
    let source = if resolved.cholesky.is_some()
        && resolved.active_space.as_ref().is_some_and(|a| a.enclosed)
    {
        qemicore_ints::backend::native::mcmurchie_davidson::canonical_eri::workspace_bytes(
            ctx, basis,
        )? + 8192
    } else {
        0
    };
    // An environment's tables live beside the field they polarise. Counting
    // them builds the cavity, so a surface above the element ceiling or an
    // atom with no vendored radius is refused here, before anything runs.
    let environment =
        crate::environment::workspace_bytes(ctx, resolved.environment.as_ref(), mol, n)?;
    // A dispersion correction's tables, as the library admits them; its atom
    // ceiling is refused here, before the field runs.
    // On the analytic-Hessian route its own Hessian is held beside the
    // electronic one.
    let environment = match crate::dispersion::resolve(&resolved.spec)? {
        Some(request) => environment
            .saturating_add(crate::dispersion::workspace_bytes(
                &request,
                mol.len(),
                resolved.spec.task.prop != "energy",
            )?)
            .saturating_add(if crate::frequency_response::requested(&resolved.spec) {
                qemicore_dft::dispersion::hessian::workspace_bytes(mol.len())
            } else {
                0
            }),
        None => environment,
    };
    let coupled_cluster = coupled_cluster_memory(resolved, mol, n)?;
    // The anharmonic stage's tables, beside the one gradient at a time it
    // evaluates; the structure's own refusals are given here first.
    let anharmonic = match resolved.anharmonic.as_ref() {
        Some(controls) => {
            crate::anharmonic::workspace_bytes(controls, crate::anharmonic::admit_geometry(mol)?)?
        }
        None => 0,
    };
    Ok(estimator_memory(resolved)
        .saturating_add(anharmonic)
        .saturating_add(environment)
        .saturating_add(coupled_cluster)
        .saturating_add(excitation_memory(resolved, mol, n, coupled_cluster)?)
        .saturating_add(multireference_memory(resolved, mol, n)?)
        .saturating_add(source)
        .saturating_add(crate::resource_active_bound::workspace_bytes(
            resolved, mol, n,
        )?)
        .saturating_add(crate::resource_active_correction::workspace_bytes(
            resolved, mol, n,
        )?)
        .saturating_add(crate::resource_spectral::workspace_bytes(resolved, mol, n)?)
        .saturating_add(crate::resource_thc::workspace_bytes(resolved, n)?)
        .saturating_add(crate::resource_precision::workspace_bytes(resolved, n)?)
        .saturating_add(crate::resource_allocation::workspace_bytes(resolved, n)?)
        .saturating_add(crate::resource_df_allocation::workspace_bytes(resolved, n)?)
        .saturating_add(crate::resource_joint::workspace_bytes(resolved, n)?)
        .saturating_add(crate::resource_factory_optimization::workspace(
            &resolved.spec,
            n,
        )?)
        .saturating_add(crate::resource_sparsity::workspace_bytes(resolved, n)?))
}

fn molecular_cost(canonical: &JobSpec) -> CostEstimate {
    if crate::resource_active_bound::requested(canonical) {
        return CostEstimate::NotYet {
            not_yet:
                "no calibrated timing model covers enclosed full-sector active-space comparison"
                    .into(),
        };
    }
    if crate::resource_factory_optimization::any_requested(canonical) {
        return CostEstimate::NotYet {
            not_yet: "no calibrated timing model covers complete physical factory optimization"
                .into(),
        };
    }
    if crate::resource_joint::requested(canonical) {
        return CostEstimate::NotYet {
            not_yet: "no calibrated timing model covers complete cross-representation allocation"
                .into(),
        };
    }
    molecular_reference_cost(canonical)
}

fn molecular_reference_cost(canonical: &JobSpec) -> CostEstimate {
    if crate::isotope_spectrum::requested(canonical) {
        return CostEstimate::NotYet {
            not_yet: "no calibrated timing model covers complete isotope spectra".into(),
        };
    }
    if crate::rotor_jobs::requested(canonical) {
        return CostEstimate::NotYet {
            not_yet: "no calibrated timing model covers supplied-rotor cutoff refinement".into(),
        };
    }
    if crate::resource_active_correction::requested(canonical) {
        return CostEstimate::NotYet {
            not_yet: "no calibrated timing model covers selected-space CASCI/SC-NEVPT2 correction"
                .into(),
        };
    }
    if canonical
        .task
        .encoding
        .as_ref()
        .is_some_and(|e| e.sf_allocation.is_some() || e.df_allocation.is_some())
    {
        return CostEstimate::NotYet {
            not_yet:
                "the SCF cost model does not cover joint SF/DF factorization/width/QPE allocation"
                    .into(),
        };
    }
    if canonical
        .task
        .encoding
        .as_ref()
        .and_then(|e| e.thc)
        .is_some_and(|t| t.replacement_target_ha.is_some())
    {
        return CostEstimate::NotYet {
            not_yet: "the SCF cost model does not cover automatic THC rank search".into(),
        };
    }
    if canonical
        .task
        .encoding
        .as_ref()
        .and_then(|e| e.thc)
        .is_some_and(|t| t.objective == Some(qemicore_common::schema::job::ThcObjective::Integrals))
    {
        return CostEstimate::NotYet {
            not_yet: "the SCF cost model does not cover full-integral THC nonlinear fitting".into(),
        };
    }
    if canonical.task.sparsity.is_some() {
        return CostEstimate::NotYet {
            not_yet: "no calibrated timing model covers streamed coefficient sparsity profiles"
                .into(),
        };
    }
    if canonical.task.spectral.is_some() {
        return CostEstimate::NotYet { not_yet: "no calibrated timing model covers factorization plus restarted spectral-sector iteration".into() };
    }
    if canonical.task.counterpoise.is_some() {
        return CostEstimate::NotYet {not_yet:"the single-point SCF model does not cover own/full-basis fragment counterpoise calculations".into()};
    }
    if canonical.engine.response.as_deref() == Some("analytic")
        || crate::ks_response::raman_requested(canonical)
        || crate::open_response::raman_requested(canonical)
        || crate::infrared_response::requested(canonical)
        || crate::frequency_response::requested(canonical)
    {
        return CostEstimate::NotYet {
            not_yet: "the SCF cost model does not include coupled-perturbed response solves".into(),
        };
    }
    if canonical.task.bader.is_some() {
        return CostEstimate::NotYet {not_yet: "the SCF cost model does not include uniform-grid density sampling and Bader partitioning".into()};
    }
    if canonical.task.hirshfeld_i.is_some() {
        return CostEstimate::NotYet { not_yet: "the SCF cost model does not include integer-ion references and iterative Hirshfeld partitioning".into() };
    }
    if canonical.task.resp_ensemble.is_some() {
        return CostEstimate::NotYet {
            not_yet:
                "the single-point cost model does not cover multiple SCFs and joint RESP surfaces"
                    .into(),
        };
    }
    let seconds =
        crate::settings::predictor(canonical)(&canonical.method.method, &canonical.method.basis);
    if seconds.is_finite() {
        CostEstimate::Predicted {
            seconds,
            model: crate::contract::COST_MODEL.to_string(),
            confidence: "heuristic".to_string(),
        }
    } else {
        CostEstimate::NotYet {
            not_yet: "the cost model covers the ladder's bases and this one is \
                      outside it, or cannot be built for this molecule"
                .into(),
        }
    }
}

fn ensemble_memory(
    ctx: &qemicore_common::ctx::Ctx,
    spec: &JobSpec,
    functions: usize,
    mol: &qemicore_mol::Molecule,
    scf_bytes: u64,
) -> Result<u64> {
    if spec.task.resp_ensemble.is_none() {
        return Ok(scf_bytes);
    }
    // Conservative retained densities + core surface/solve reservations;
    // a second native SCF may overlap the primary reference workspace.
    Ok(scf_bytes
        .saturating_mul(2)
        .saturating_add(crate::resp::owned::workspace_bytes(
            ctx, mol, functions, &spec.task,
        )?))
}

fn calibration(
    mp2: bool,
    mol: &qemicore_mol::Molecule,
    basis: &BasisSet,
) -> Vec<qemicore_common::schema::error_term::CalibrationInfo> {
    if !mp2 {
        return Vec::new();
    }
    // No energy is predicted here: only the model's provenance and envelope
    // are returned, not the zero-scaled placeholder interval.
    crate::contract::mp2_method_term(0.0)
        .map(|term| crate::contract::assess_mp2_term(term, mol, basis))
        .and_then(|term| term.calibration)
        .into_iter()
        .collect()
}
