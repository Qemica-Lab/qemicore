//! Ordinary energy jobs using one retained interaction from SCF through MP2.
use qemicore_basis::BasisSet;
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    hash::content_hash,
    schema::{
        interaction::{InteractionFit, InteractionInfo, InteractionSpec},
        job::JobSpec,
        plan::{BasisNeed, CostEstimate, MemoryNeed, PLAN_SCHEMA, PlanDocument},
        result::{CalcResult, FactorizationInfo, PlanInfo, Status},
    },
    units::Energy,
};
use qemicore_ints::{Screening, cholesky};
use qemicore_mol::Molecule;
use qemicore_resource::{encoding::DoubleFactorized, thc};
use qemicore_scf::finite_basis as fb;
use qemicore_tensor::{dense::Matrix, mean_field::TwoElectron, workspace::Reservation};

mod automatic;
mod config;
mod ensemble;
mod exports;
mod model;
mod nuclear_energy;
mod properties;
mod reference;
mod resource;

pub(crate) use resource::refresh as refresh_resource_binding;
mod response;
mod selection;
mod selection_report;
mod solve;

mod family_allocation;
mod family_config;
mod family_decision;
mod family_driver;
#[cfg(test)]
mod family_driver_tests;
#[cfg(test)]
mod family_evaluation;
mod family_history;
mod family_provider;
mod family_result;
mod family_validation;

const PARSER_BYTES: u64 = 32 << 20;
const CONVENTION: &str = "native-ao-shared-interaction/1";
const OMISSION: &str = "Retained AO interaction: source Cholesky and spectral/THC coefficient residuals are not molecular energy error bounds. Basis, model, provider truncation, correlation and floating-point errors are not fully estimated; no calibrated physical accuracy or global SCF/THC optimum is certified.";

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "engine.interaction".into(),
        message: message.into(),
    }
}

pub(crate) fn capabilities() -> serde_json::Value {
    let mut result = serde_json::json!({
        "request": "engine.interaction", "result": "factorization.interaction",
        "kinds": ["spectral", "thc", "automatic"], "methods": ["HF", "RHF", "UHF", "ROHF", "MP2"],
        "properties": ["energy", "resource", "polarizability", "gradient", "optimize", "frequencies"], "max_aos": 128, "max_atoms": 128, "guess": "core",
        "source": "unscreened native direct Cholesky", "same_interaction_scf_mp2": true,
        "restricted_fno": true, "unrestricted_fno": false, "rohf_mp2": false,
        "physical_accuracy_certified": false, "external_resources_required": false,
        "verification_in_progress": false, "energy_verification_in_progress": false,
        "same_interaction_scf_resource": true, "resource_active_space": true,
        "resource_active_space_methods": ["HF", "RHF", "MP2"],
        "resource_active_space_selections": ["window", "natural", "entropy", "avas"],
        "enclosed_active_source": crate::resource_active_bound::retained::capabilities(),
        "resource_active_space_open_shell": false,
        "resource_allocation": true, "resource_allocation_encodings": ["single-factorization", "double-factorization"],
        "resource_allocation_max_df_thresholds": 128,
        "resource_parallel_factory": true, "resource_parallel_factory_counts": [1, 2, 3, 4],
        "resource_spectral": true, "resource_spectral_methods": ["HF", "RHF", "MP2"],
        "resource_spectral_additional_threshold": 0.0,
        "resource_sparsity": true, "resource_sparsity_max_thresholds": 64,
        "resource_sparsity_prunes_hamiltonian": false,
        "reference_density_properties": true,
        "reference_properties_verification_in_progress": false,
        "property_density": "full retained SCF reference, not correlated or active-space density",
        "property_max_electric_rank": 4,
        "resource_allocation_relative_to": "retained full/active Hamiltonian, not original source or physical energy",
        "resource_frame": "full retained restricted/ROHF or UHF alpha spatial frame; selected closed-shell restricted frame when requested",
        "limitations": OMISSION
    });
    let fields = result.as_object_mut().expect("capability object");
    fields.insert(
        "reference_charge_schemes".into(),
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
        ]),
    );
    fields.insert("reference_partitions".into(), partition_capabilities());
    fields.insert("reference_stockholder".into(), stockholder_capabilities());
    fields.insert(
        "reference_ionic_stockholder".into(),
        ionic_stockholder_capabilities(),
    );
    fields.insert("reference_localization".into(), localization_capabilities());
    fields.insert("reference_exports".into(), exports::capabilities());
    fields.insert("static_response".into(), response::capabilities());
    insert_nuclear_capabilities(fields);
    insert_resp_capabilities(fields);
    fields.insert("thc_rank_search".into(), true.into());
    fields.insert(
        "thc_rank_search_verification_in_progress".into(),
        false.into(),
    );
    fields.insert(
        "thc_rank_search_requires_full_overlap_rank".into(),
        true.into(),
    );
    fields.insert("automatic_interaction_family_selection".into(), true.into());
    fields.insert(
        "automatic_family_verification_in_progress".into(),
        false.into(),
    );
    fields.insert(
        "automatic_family".into(),
        serde_json::json!({
            "objective": "logical_toffolis",
            "max_candidates": qemicore_common::schema::interaction_family::MAX_CANDIDATES,
            "properties": ["resource"],
            "requires_full_overlap_rank": true,
            "cache_validation": "complete-native-candidate-replay",
            "limitations": family_history::LIMITS,
        }),
    );
    result
}

fn insert_resp_capabilities(fields: &mut serde_json::Map<String, serde_json::Value>) {
    fields.insert(
        "reference_resp_constraints".into(),
        serde_json::json!([
            "manual",
            "labelled-topology",
            "native-sdf-mol2-import",
            "mapped-conformer-sites"
        ]),
    );
    fields.insert(
        "reference_resp_mapped".into(),
        crate::capabilities::mapped_resp_capabilities(),
    );
    fields.insert("reference_resp_ensemble".into(), true.into());
    fields.insert(
        "reference_resp_ensemble_verification_in_progress".into(),
        false.into(),
    );
    fields.insert(
        "reference_resp_ensemble_limits".into(),
        resp_ensemble_capabilities(),
    );
    fields.insert(
        "reference_charges_verification_in_progress".into(),
        false.into(),
    );
}

fn insert_nuclear_capabilities(fields: &mut serde_json::Map<String, serde_json::Value>) {
    fields.insert("nuclear_gradient".into(), nuclear_energy::capabilities());
    fields.insert(
        "frequencies".into(),
        nuclear_energy::frequency_capabilities(),
    );
    fields.insert(
        "optimization".into(),
        nuclear_energy::optimization_capabilities(),
    );
}

fn resp_ensemble_capabilities() -> serde_json::Value {
    serde_json::json!({
        "maximum_conformers": qemicore_props::esp::resp::ensemble::MAX_CONFORMERS,
        "maximum_additional_geometry_bytes": crate::resp::ensemble::MAX_INPUT_BYTES,
        "provenance": "props.resp.ensemble.retained",
        "cache_validation": "complete-native-ensemble-replay",
        "additional_references": "same-provider-recipe-native-scf-only",
        "automatic_family_frame": "full-canonical-per-geometry"
    })
}

fn partition_capabilities() -> serde_json::Value {
    serde_json::json!({
        "schemes": ["becke", "bader"],
        "verification_in_progress": false,
        "becke_independent_grid": true,
        "bader_box_spacing_refinement": true,
        "bader_max_grid_points": qemicore_props::bader::MAX_POINTS,
        "family_cache": "complete-native-replay-preserving-refinement-stop",
        "additional_scf": false,
        "physical_accuracy_certified": false,
    })
}

fn stockholder_capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "task.charges", "result": "props.hirshfeld",
        "schemes": ["hirshfeld", "cm5"], "methods": ["HF", "RHF", "UHF", "ROHF", "MP2"],
        "density": "full retained SCF reference; alpha plus beta for open shells",
        "atomic_references": "native fractional-occupation neutral atoms",
        "atomic_reference_reuse": "per element per partition",
        "additional_molecular_scf": false, "additional_atomic_scf": true,
        "grid": "ordinary non-DFT default", "independent_grid": false,
        "renormalized": false, "cm5": true, "hirshfeld_i": false,
        "cm5_correction": {
            "convention": "retained-native-cm5/1", "elements": "H-Ar",
            "raw_result": "props.hirshfeld.charges",
            "corrected_result": "props.hirshfeld.cm5",
            "additional_atomic_scf": false, "additional_molecular_scf": false,
            "cm5m": false, "parameter_provenance": "data/cm5",
        },
        "self_consistent_corruption_requires_native_audit": true,
        "physical_accuracy_certified": false, "external_resources_required": false,
        "verification_in_progress": false,
    })
}

fn ionic_stockholder_capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "task.charges", "schemes": ["hirshfeld-i"],
        "result": "props.hirshfeld_i", "convention": "retained-native-ionic-stockholder/1",
        "atomic_method": crate::hirshfeld_i::METHOD,
        "methods": ["HF", "RHF", "UHF", "ROHF", "MP2"],
        "density": "full retained SCF reference; alpha plus beta for open shells",
        "atomic_references": "native integer-ion RHF/ROHF with analytic spherical averaging",
        "atomic_reference_reuse": "lazy, per element and integer electron count per partition",
        "reference_electrons": "Z-2..Z+2 clipped to 0..20; unavailable ions and extrapolation refused",
        "additional_molecular_scf": false, "additional_atomic_scf": true,
        "grid": "task.charge_grid", "independent_grid": true,
        "controls": "task.hirshfeld_i", "whole_workspace_admission": true,
        "cycle_limited_results": true, "fixed_cache_nonconverged_reuse": false,
        "family_cache": "complete-native-replay-preserving-convergence",
        "self_consistent_corruption_requires_native_audit": true,
        "renormalized": false, "cm5": false,
        "external_resources_required": false, "physical_accuracy_certified": false,
        "verification_in_progress": false,
    })
}

fn localization_capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "task.localize", "result": "props.localized",
        "schemes": ["boys", "pipek-mezey"],
        "methods": ["HF", "RHF", "MP2"],
        "frame": "actual full occupied restricted SCF reference",
        "starting_frame_hash": "factorization.interaction.properties.occupied_orbitals_hash",
        "open_shell": false, "additional_scf": false,
        "correlated_or_active_only_orbitals": false,
        "self_consistent_corruption_requires_native_audit": true,
        "global_optimum_certified": false, "physical_accuracy_certified": false,
        "external_resources_required": false, "verification_in_progress": false,
    })
}

pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.engine.interaction.is_some()
}

/// Serialized-byte limit and admitted decoded storage for native-replayed cache reads.
pub(crate) fn native_replay_cache_bounds(spec: &JobSpec) -> Option<(u64, u64)> {
    (automatic::requested(spec) || ensemble::requested(spec) || nuclear_energy::requested(spec))
        .then_some((
            automatic::CACHE_PAYLOAD_BYTES,
            automatic::CACHE_STORAGE_BYTES,
        ))
}

pub(crate) fn enclosed_family_cache_bounds(spec: &JobSpec) -> Result<Option<(u64, u64)>> {
    family_allocation::cache_bounds(spec)
}

pub(crate) fn replay_native(
    ctx: &Ctx,
    spec: &JobSpec,
    stored: Option<CalcResult>,
    consume: impl FnOnce(CalcResult, bool, Option<CalcResult>) -> Result<CalcResult>,
) -> Result<CalcResult> {
    if !spec.task.cubes.is_empty() || spec.task.molden {
        return Err(invalid("file-export requests bypass native cache replay"));
    }
    if automatic::requested(spec) {
        automatic::replay(ctx, spec, stored, consume)
    } else if nuclear_energy::requested(spec) {
        nuclear_energy::replay(ctx, spec, stored, consume)
    } else {
        ensemble::replay(ctx, spec, stored, consume)
    }
}

pub(crate) fn canonical(spec: &JobSpec) -> Result<JobSpec> {
    config::resolve(spec).map(|(s, _)| s)
}

struct Input<'a> {
    spec: JobSpec,
    resolved: crate::settings::Resolved,
    mol: Molecule,
    basis: BasisSet,
    hirshfeld_bytes: u64,
    moment_bytes: u64,
    exports: exports::Plan,
    bytes: u64,
    nuclear_total: Option<u64>,
    _memory: Reservation<'a>,
}

impl Input<'_> {
    /// Native envelopes include response work. Export owners are separate root-funded
    /// siblings; a family can retain the previous winner and current candidate.
    /// Fixed jobs additionally retain atomic population output beyond provider
    /// teardown; family and nuclear paths already own complete result envelopes.
    fn total_bytes(&self) -> Result<u64> {
        if let Some(bytes) = self.nuclear_total {
            return Ok(bytes);
        }
        let extra = if automatic::requested(&self.spec) {
            exports::add(self.exports.bytes, self.exports.bytes)?
        } else {
            exports::add(
                self.exports.bytes,
                crate::execute::population::output_bytes(self.mol.len())?,
            )?
        };
        exports::add(self.bytes, extra)
    }
}

fn load<'a>(ctx: &'a Ctx, spec: &JobSpec) -> Result<Input<'a>> {
    ctx.check_cancelled()?;
    let memory = Reservation::new(ctx, PARSER_BYTES)?;
    let (spec, resolved) = config::resolve(spec)?;
    let mol = crate::settings::molecule_of(&spec)?;
    if mol.len() > 128 {
        return Err(invalid("at most 128 atoms supported"));
    }
    let basis = BasisSet::build(&spec.method.basis, &mol)?;
    let n = basis.n_functions();
    if n == 0 || n > 128 {
        return Err(invalid("requires 1 through 128 AO functions"));
    }
    if spec.task.prop == "resource" && n < 2 {
        return Err(invalid(
            "resource circuits require at least two spatial orbitals",
        ));
    }
    let occ = mol.occupation()?;
    let flavour = crate::execute::flavour_for(&spec.method.method, spec.mol.mult, &occ)?;
    config::validate_active_dimensions(&resolved, occ.alpha, n)?;
    if flavour == crate::execute::Flavour::Uhf && resolved.fno_threshold.is_some() {
        return Err(invalid("unrestricted FNO is not implemented"));
    }
    if spec.method.method == "MP2" && (occ.alpha >= n || occ.beta >= n) {
        return Err(invalid(
            "MP2 requires at least one virtual orbital in each spin channel",
        ));
    }
    let hirshfeld_bytes = properties::hirshfeld_workspace(ctx, &resolved, &mol, &basis)?;
    let moment_bytes = qemicore_props::native_moments::workspace_bytes(ctx, &mol, &basis)?;
    let exports = exports::plan(ctx, &resolved, &mol, &basis, flavour)?;
    let bytes = config::workspace(
        n,
        spec.engine.interaction.as_ref().expect("resolved"),
        &resolved,
        &mol,
        hirshfeld_bytes,
        moment_bytes,
    )?;
    ctx.check_cancelled()?;
    let mut input = Input {
        spec,
        resolved,
        mol,
        basis,
        hirshfeld_bytes,
        moment_bytes,
        exports,
        bytes,
        nuclear_total: None,
        _memory: memory,
    };
    if response::requested(&input.spec) {
        let provider = config::provider_workspace(
            n,
            input.spec.engine.interaction.as_ref().expect("resolved"),
        )?;
        input.bytes = exports::add(input.bytes, response::workspace(ctx, &input, provider)?)?;
    }
    if nuclear_energy::requested(&input.spec) {
        input.nuclear_total = Some(nuclear_energy::total_bytes(ctx, &input)?);
    }
    ctx.check_cancelled()?;
    Ok(input)
}

fn info(spec: &JobSpec) -> PlanInfo {
    let kind = match spec.engine.interaction.as_ref().expect("resolved") {
        InteractionSpec::Automatic { .. } => "automatic",
        InteractionSpec::Spectral { .. } => "spectral",
        InteractionSpec::Thc { .. } => "thc",
    };
    let rank_note = if automatic::requested(spec) {
        " Compare every declared canonical-frame provider using its actual retained SCF and full/active resource rows. Logical-Toffoli selection and the provider-only allowance do not certify complete physical accuracy."
    } else if matches!(
        &spec.engine.interaction,
        Some(InteractionSpec::Thc {
            replacement_target_ha: Some(_),
            ..
        })
    ) {
        " Full-rank canonical-frame THC replacement search up to the requested rank ceiling; one selected interaction for every consumer."
    } else {
        ""
    };
    let response_note = if response::requested(spec) {
        " Static electronic polarizability reuses this full SCF reference and retained interaction; no additional SCF or correlated/finite-frequency response."
    } else {
        ""
    };
    PlanInfo {
        level: format!("{}/{}/{}", spec.method.method, spec.method.basis, kind),
        rationale: format!(
            "Pinned same-interaction native {kind} SCF/correlation; core guess, unscreened direct source Cholesky; {OMISSION}{rank_note}{response_note}{}",
            nuclear_energy::plan_note(spec)
        ),
        contract: None,
    }
}

pub(crate) fn plan(ctx: &Ctx, spec: &JobSpec) -> Result<PlanDocument> {
    let input = load(ctx, spec)?;
    let n = input.basis.n_functions() as u64;
    let required = input.total_bytes()?;
    let dense_bytes = 8 * n.pow(4);
    let limit = ctx.memory().limit();
    Ok(PlanDocument {
        ecp: None,
        x2c: None, schema: PLAN_SCHEMA.into(), run_id: input.spec.content_hash()?.short(),
        formula: input.mol.formula(), plan: info(&input.spec),
        basis: BasisNeed { name: input.basis.name.clone(), functions: input.basis.n_functions(), auxiliary_functions: None },
        memory: MemoryNeed { fock: match input.spec.engine.interaction { Some(InteractionSpec::Spectral { .. }) => "spectral", Some(InteractionSpec::Automatic { .. }) => "automatic", _ => "thc" }.into(), dense_bytes, fitted_bytes: None,
            required_bytes: required, ceiling_bytes: limit, fits: required <= limit, dense_fits: dense_bytes <= limit },
        cost: CostEstimate::NotYet { not_yet: "No calibrated retained-interaction timing model; shape admission uses worst-case source rank, not predicted compression. Planning does not certify metric conditioning, fit quality or SCF convergence.".into() },
        calibration: Vec::new(), spec: input.spec,
    })
}

fn basis_hash(input: &Input<'_>) -> Result<String> {
    let shells: Vec<_> = input
        .basis
        .shells
        .iter()
        .map(|s| {
            (
                s.atom,
                [s.center.x, s.center.y, s.center.z],
                s.l,
                s.pure,
                &s.exponents,
                &s.coefficients,
            )
        })
        .collect();
    let atoms: Vec<_> = input
        .mol
        .atoms
        .iter()
        .map(|a| (a.z, [a.position.x, a.position.y, a.position.z]))
        .collect();
    Ok(content_hash(
        &(input.mol.charge, input.mol.multiplicity, atoms, shells),
        "shared-interaction-ao-basis/1",
    )?
    .to_string())
}

fn retained_hash(
    ctx: &Ctx,
    n: usize,
    count: usize,
    mut factor: impl FnMut(usize) -> Result<Matrix<f64>>,
) -> Result<String> {
    let mut hash = content_hash(&(n, count), "shared-interaction-factors/1")?.to_string();
    for i in 0..count {
        ctx.check_cancelled()?;
        let matrix = factor(i)?;
        hash = content_hash(
            &(hash, i, matrix.as_slice()),
            "shared-interaction-factor-chain/1",
        )?
        .to_string();
    }
    Ok(hash)
}

fn with_provider<T>(
    ctx: &Ctx,
    input: &Input<'_>,
    consume: impl FnOnce(&Ctx, model::Model<'_, '_>, u64, FactorizationInfo) -> Result<T>,
) -> Result<T> {
    let native_bytes = ensemble::native_bytes(input)?;
    let _memory = Reservation::new(ctx, native_bytes - PARSER_BYTES)?;
    let n = input.basis.n_functions();
    // Keep input/source/reference/hash storage distinct from native reservations.
    let source = 64 * (n as u64).pow(4) + 1024 * (n as u64).pow(2);
    let work = ctx
        .child("interaction")
        .with_memory_limit(native_bytes - PARSER_BYTES - source);
    let request = input.spec.engine.interaction.as_ref().expect("resolved");
    let threshold = match request {
        InteractionSpec::Automatic { .. } => {
            return Err(invalid(
                "automatic requests require the native family driver",
            ));
        }
        InteractionSpec::Spectral {
            cholesky_threshold, ..
        }
        | InteractionSpec::Thc {
            cholesky_threshold, ..
        } => *cholesky_threshold,
    };
    let cd =
        cholesky::decompose_direct(&work, &input.basis, threshold, Screening { threshold: 0.0 })?;
    let mut vectors = Vec::with_capacity(cd.rank.max(1));
    for row in cd.vectors.chunks_exact(n * n) {
        ctx.check_cancelled()?;
        // Cholesky factors are row-major; the native factors are symmetric.
        vectors.push(Matrix::from_col_major(n, n, row.to_vec())?.transpose());
    }
    if vectors.is_empty() {
        vectors.push(Matrix::zeros(n, n));
    }
    let mut report = FactorizationInfo {
        interaction: Some(InteractionInfo {
            family: None,
            convention: CONVENTION.into(),
            request: request.clone(),
            basis_hash: basis_hash(input)?,
            retained_hash: String::new(),
            source_rank: cd.rank,
            source_residual_trace: cd.residual_trace,
            spectral_eigenvectors: None,
            thc: None,
            selection: None,
            resource: None,
            properties: None,
            limitations: OMISSION.into(),
        }),
        rank: cd.rank,
        pairs: n * n,
        residual: cd.residual,
        compression: cd.compression(),
    };
    if let Some(controls) = config::rank_controls(request, n)? {
        return selected_provider(&work, input, &vectors, controls, report, consume);
    }
    let record = report.interaction.as_mut().expect("initialized");
    match request {
        InteractionSpec::Automatic { .. } => Err(invalid(
            "automatic requests require the native family driver",
        )),
        InteractionSpec::Spectral {
            spectral_threshold, ..
        } => {
            let provider = DoubleFactorized::from_vectors(&work, &vectors, *spectral_threshold)?;
            record.spectral_eigenvectors = Some(provider.summary().eigenvectors);
            record.retained_hash = retained_hash(&work, n, vectors.len(), |i| {
                provider.reconstruct_factor(&work, i)
            })?;
            let bytes = provider.mean_field_workspace_bytes()?;
            consume(&work, model::Model::Spectral(&provider), bytes, report)
        }
        InteractionSpec::Thc { rank, .. } => {
            let leaves = thc::pair_leaves(&work, n, *rank)?;
            let provider = thc::fit_thc(&work, &vectors, &leaves, config::fit_settings(request)?)?;
            record.thc = Some(selection_report::fit(&provider));
            record.retained_hash = retained_hash(&work, n, vectors.len(), |i| {
                provider.reconstruct_factor(&work, i)
            })?;
            let bytes = provider.mean_field_workspace_bytes()?;
            consume(&work, model::Model::Thc(&provider), bytes, report)
        }
    }
}

fn selected_provider<T>(
    work: &Ctx,
    input: &Input<'_>,
    vectors: &[Matrix<f64>],
    controls: thc::rank::Controls,
    mut report: FactorizationInfo,
    consume: impl FnOnce(&Ctx, model::Model<'_, '_>, u64, FactorizationInfo) -> Result<T>,
) -> Result<T> {
    use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
    let n = input.basis.n_functions();
    let overlap = MdEngine.one_electron(
        work,
        &input.mol,
        &input.basis,
        OneElectronOperator::Overlap,
        Derivative::Value,
    )?;
    let threshold = input.resolved.scf.linear_dependency_threshold;
    let _wire = Reservation::new(
        work,
        selection_report::workspace_bytes(n, controls.max_rank)?,
    )?;
    selection::with_provider(work, &overlap, vectors, controls, threshold, |selected| {
        let record = report.interaction.as_mut().expect("initialized");
        record.thc = Some(selection_report::fit(&selected.search.fit));
        record.selection = Some(selection_report::build(&selected, controls, threshold));
        record.retained_hash = retained_hash(work, n, vectors.len(), |i| {
            selected.ao.reconstruct_factor(work, i)
        })?;
        let bytes = selected.ao.mean_field_workspace_bytes()?;
        consume(
            work,
            model::Model::SelectedThc {
                fit: &selected.search.fit,
                ao: selected.ao,
                back: &selected.frame.back,
            },
            bytes,
            report,
        )
    })
}

fn initial_result(ctx: &Ctx, input: &Input<'_>) -> Result<CalcResult> {
    let mut result = CalcResult::failed(
        crate::run_info(ctx, &input.spec.content_hash()?.short(), 0.0),
        input.mol.formula(),
        invalid("interaction calculation not completed"),
    );
    result.plan = info(&input.spec);
    result.run.engine = "native-md/shared-interaction".into();
    Ok(result)
}

/// Evaluate this exact retained provider once, including its actual reference,
/// properties and full/active resource rows. The caller owns and admits the result.
fn evaluate(
    work: &Ctx,
    input: &Input<'_>,
    provider: model::Model<'_, '_>,
    bytes: u64,
    mut report: FactorizationInfo,
    result: &mut CalcResult,
    output_ctx: &Ctx,
) -> Result<exports::Owned> {
    selection_report::warn_unmet(
        report.interaction.as_ref().expect("provider report"),
        &mut result.warnings,
    );
    let frame = solve::run(
        work,
        input,
        provider.provider(),
        bytes,
        report.interaction.as_ref().expect("provider report"),
        result,
        output_ctx,
    )?;
    report
        .interaction
        .as_mut()
        .expect("provider report")
        .properties = Some(frame.properties.clone());
    if input.spec.task.prop == "resource" {
        let source = report.interaction.as_mut().expect("provider report");
        let (estimate, provenance) = resource::run(work, input, provider, &frame, source)?;
        result.resource = Some(estimate);
        source.resource = Some(provenance);
        crate::resource_thc::allocation::warn(result.resource.as_ref(), &mut result.warnings);
        crate::resource_allocation::warn_unfinished(result.resource.as_ref(), &mut result.warnings);
        crate::resource_df_allocation::warn_unfinished(
            result.resource.as_ref(),
            &mut result.warnings,
        );
        crate::resource_spectral::warn_unfinished(result.resource.as_ref(), &mut result.warnings);
    }
    result.factorization = Some(report);
    result.unc.omitted.push(OMISSION.into());
    work.check_cancelled()?;
    Ok(frame.exports)
}

#[cfg(test)]
pub(crate) fn execute(ctx: &Ctx, spec: &JobSpec) -> Result<CalcResult> {
    execute_with_exports(ctx, spec).map(|(result, _)| result)
}

pub(crate) fn execute_with_exports(
    ctx: &Ctx,
    spec: &JobSpec,
) -> Result<(CalcResult, crate::execute::Exports)> {
    ctx.check_cancelled()?;
    let input = load(ctx, spec)?;
    if automatic::requested(spec) {
        return automatic::execute(ctx, spec, &input);
    }
    if nuclear_energy::requested(&input.spec) {
        return nuclear_energy::execute(ctx, spec, &input);
    }
    let started = std::time::Instant::now();
    // Unlike family/nuclear results, fixed output otherwise escapes the lexical
    // provider envelope. Keep its admission through final result handoff.
    let mut population_memory = None;
    let mut result = initial_result(ctx, &input)?;
    // Canonical identity intentionally drops these caller-only annotations.
    result.run.intent.clone_from(&spec.task.intent);
    result.run.experiment.clone_from(&spec.task.experiment);
    let calculation = ctx
        .memory()
        .check(input.total_bytes()? - PARSER_BYTES)
        .and_then(|()| {
            population_memory = Some(
                ctx.reserve_memory(crate::execute::population::output_bytes(input.mol.len())?)?,
            );
            with_provider(ctx, &input, |work, provider, bytes, report| {
                evaluate(work, &input, provider, bytes, report, &mut result, ctx)
            })
        });
    let exports = match calculation {
        Ok(exports) => {
            result.status = Status::Warn;
            result.error = None;
            result.diag.converged = true;
            exports
        }
        Err(error) => {
            result.polarizability = None;
            if response::requested(&input.spec) {
                // A late cancellation must not expose raw response diagnostics
                // after the accompanying polarizability has been discarded.
                result.factorization = None;
            }
            result.status = Status::Fail;
            result.error = Some(error);
            result.diag.converged = false;
            exports::Owned::default()
        }
    };
    result.run.wall_seconds = started.elapsed().as_secs_f64();
    Ok((result, exports.into_exports()))
}

pub(crate) fn cached_input(
    ctx: &Ctx,
    spec: &JobSpec,
    has_store: bool,
) -> Result<Option<FactorizationInfo>> {
    if !requested(spec) || !has_store || !spec.task.cubes.is_empty() || spec.task.molden {
        return Ok(None);
    }
    let input = load(ctx, spec)?;
    // Cache lookup must admit the complete job, including fixed-provider
    // population output that outlives the native provider workspace.
    ctx.memory().check(input.total_bytes()? - PARSER_BYTES)?;
    if automatic::requested(spec) || ensemble::requested(spec) || nuclear_energy::requested(spec) {
        return Ok(None);
    }
    with_provider(ctx, &input, |_, _, _, record| Ok(Some(record)))
}

pub(crate) fn is_current(
    ctx: &Ctx,
    result: &CalcResult,
    expected: Option<&FactorizationInfo>,
    spec: &JobSpec,
) -> bool {
    // Retained optimization requires its own complete native trajectory replay.
    // This metadata-only path must never admit it, including ordinary requests.
    if result.opt.as_ref().is_some_and(|o| o.retained.is_some())
        || result.freq.as_ref().is_some_and(|f| f.retained.is_some())
    {
        return false;
    }
    // The legacy metadata-only guard cannot validate automatic candidate SCFs.
    if automatic::requested(spec) || ensemble::requested(spec) || nuclear_energy::requested(spec) {
        return false;
    }
    if !requested(spec) {
        return result
            .gradient
            .as_ref()
            .is_none_or(|g| g.retained.is_none())
            && result
                .factorization
                .as_ref()
                .is_none_or(|f| f.interaction.is_none());
    }
    // A response is accepted only under its explicit request and typed binding.
    if (!response::requested(spec) && result.polarizability.is_some())
        || result.hyperpolarizability.is_some()
    {
        return false;
    }
    let (Some(mut expected), Some(actual)) = (expected.cloned(), result.factorization.as_ref())
    else {
        return false;
    };
    let Some(source) = actual.interaction.as_ref() else {
        return false;
    };
    if !selection_report::bounded(source)
        || !selection_report::warnings_current(source, &result.warnings)
    {
        return false;
    }
    if source.resource.as_ref().is_some_and(|r| {
        !resource::metadata_bounded(r)
            || r.convention.len() > 128
            || r.frame.len() > 16
            || [
                &r.request_hash,
                &r.coefficients_hash,
                &r.factors_hash,
                &r.report_hash,
            ]
            .iter()
            .any(|s| s.len() != 64)
    }) {
        return false;
    }
    let Some(record) = expected.interaction.as_mut() else {
        return false;
    };
    if !response::current(ctx, result, spec, source)
        || !properties::current(ctx, result, spec, source)
    {
        return false;
    }
    record.resource.clone_from(&source.resource);
    record.properties.clone_from(&source.properties);
    actual == &expected
        && result.run.engine == "native-md/shared-interaction"
        && result.plan == info(spec)
        && result.diag.converged
        && result.unc.omitted.iter().any(|s| s == OMISSION)
        && result.energy.total.is_finite()
        && result.energy.scf.is_finite()
        && result.gradient.is_none()
        && result.fitting.is_none()
        && resource::current(ctx, result, spec, source)
}

pub(crate) fn retained_thc_report_current(
    row: &qemicore_common::schema::result::EncodingInfo,
    result: &CalcResult,
    spec: &JobSpec,
) -> bool {
    resource::thc_current(row, result, spec)
}
