//! Actual AO-factor reference and post-recompression binding, never a dense proxy.
use super::{ActiveBoundInfo, ActiveSpace, Ctx, Matrix, Result, Sector, Space, invalid, masks};
use qemicore_common::schema::{
    active_bound::{FACTOR_METHOD, FACTOR_MODEL, FactorInput, SourceResidual},
    job::{EncodingSpec, JobSpec},
};
use qemicore_ints::backend::native::mcmurchie_davidson::canonical_eri;
use qemicore_ints::cholesky::Cholesky;
use qemicore_resource::budget::active_subspace::determinants::{
    WorkPlan, transformed::factorized as native,
};

pub(crate) const OMISSION: &str = "The enclosed AO residual and active comparison do not enclose earlier AO integral generation/screening or later SF/DF encoded/register operators. Only the explicit combined finite-model correction uses outward addition; ordinary aggregate budget summation is not certified. Active recompression is included only in the active mismatch.";
pub(crate) const STORAGE_MODEL: &str = " with bounded full-target endpoint and determinant matrices for the native factor diagnostic; that diagnostic forms no AO n^4 array";
pub(crate) const BUDGET_MODEL: &str = "The separate enclosed actual AO-factorization residual uses the actual selected full frame and native canonical AO source, without a PSD premise. Active comparison includes core folding and final active recompression exactly once. The explicit combined correction covers the finite native AO-source model, not earlier integral generation/screening, physical accuracy or later encoded/register operators.";
pub(crate) const DENSE_SOURCE: &str = "native-md-held-canonical-eri/1";

/// Retained selected frame, needed after the actual active factors are recompressed.
pub(crate) struct Frame {
    pub coefficients: Matrix<f64>,
    pub space: ActiveSpace,
}

pub(crate) fn supported(spec: &JobSpec) -> bool {
    let factorized = spec.engine.cholesky_threshold.is_some();
    let names: &[&str] = if factorized {
        &["dense", "direct", "df", "auto"]
    } else {
        &["dense", "direct", "auto"]
    };
    if spec
        .engine
        .fock
        .as_deref()
        .is_some_and(|f| !names.iter().any(|s| f.eq_ignore_ascii_case(s)))
    {
        return false;
    }
    if !factorized {
        return spec.task.encoding.is_none();
    }
    if !super::construction_requested(spec) || spec.task.spectral.is_some() {
        return false;
    }
    let mut extra = spec.task.encoding.clone().unwrap_or_default();
    if let Some(s) = &extra.df_allocation
        && extra.df_rotation_precision != Some(true)
        && !crate::resource_df_allocation::rotations_requested(s)
    {
        return false;
    }
    extra.df_allocation = None;
    if extra.sf_allocation.is_some()
        && extra.thc_allocation.is_some()
        && extra.joint_allocation != Some(true)
    {
        return false;
    }
    extra.sf_allocation = None;
    if extra.thc.is_none()
        && (extra.thc_rotation_precision == Some(true)
            || extra.thc_preparation_bits.is_some()
            || extra.thc_allocation.is_some())
    {
        return false;
    }
    extra.coefficient_bits = None;
    extra.rotation_bits = None;
    extra.joint_allocation = None;
    extra.df_rotation_precision = None;
    extra.uniform_preparation = None;
    extra.thc = None;
    extra.thc_rotation_precision = None;
    extra.thc_preparation_bits = None;
    extra.thc_allocation = None;
    // Counted from the final enclosed rows; it changes none of them.
    extra.logical_counts = None;
    extra == EncodingSpec::default()
}

pub(crate) fn capabilities() -> serde_json::Value {
    let mut result = base_capabilities();
    if let Some(controls) = result["encoding_controls"].as_array_mut() {
        controls.push(serde_json::json!("thc_preparation_bits"));
        controls.push(serde_json::json!("thc_allocation"));
        controls.push(serde_json::json!("sf_allocation"));
        controls.push(serde_json::json!("df_allocation"));
        controls.push(serde_json::json!("joint_allocation"));
    }
    result["thc_preparation_enclosure"] = serde_json::json!({"method":qemicore_common::schema::thc_preparation_bound::METHOD,"native_method":native::thc::preparation::METHOD,"requires_fixed_preparation_bits":true,"implies_thc_rotation_precision":true,"replaces_base_and_legacy_preparation_terms":true,"base_evidence_preserved":true,"full_native_replay_required":true,"full_circuit_certificate":false});
    result["thc_preparation_enclosure"]["requires_fixed_preparation_bits"] =
        serde_json::json!(false);
    result["thc_preparation_enclosure"]["controls"] =
        serde_json::json!(["thc_preparation_bits", "thc_allocation"]);
    result["thc_enclosed_allocation"] = serde_json::json!({"method":qemicore_common::schema::thc_allocation::enclosed::METHOD,"fixed_and_independent_ranks":true,"prior":"maximum outward AO/active correction","point_fitting_bound_added":false,"full_native_replay_required":true,"external_runtime":false});
    result["sf_enclosed_allocation"] = serde_json::json!({"method":qemicore_common::schema::allocation::enclosed::METHOD,"uniform_method":qemicore_common::schema::allocation::enclosed::UNIFORM_METHOD,"ordered_prefix_and_coefficient_search":true,"uniform_preparation_search":true,"full_native_replay_required":true,"external_runtime":false});
    result["df_enclosed_allocation"] = serde_json::json!({"method":qemicore_common::schema::df_allocation::enclosed::METHOD,"diagnostics":"resource.df_enclosed_allocation","requires":"explicit df_rotation_precision or orbital/preparation search window","threshold_coefficient_orbital_search":true,"uniform_preparation_search":true,"prior":"maximum outward AO/active correction","full_native_replay_required":true,"external_runtime":false});
    result
}

fn base_capabilities() -> serde_json::Value {
    serde_json::json!({"method":FACTOR_METHOD,"model":FACTOR_MODEL,"requires":"engine.cholesky_threshold and construction=enclosed-hermitian","construction":native::CONSTRUCTION,"fock":["dense","direct","df","auto"],"encoding_controls":["coefficient_bits","rotation_bits","df_rotation_precision","uniform_preparation","thc","thc_rotation_precision","logical_counts"],"max_source_factors":native::MAX_FACTORS,"max_actual_factors":native::MAX_FACTORS,"compares_final_recompressed_factors":true,"active_recompression_double_counted":false,"actual_ao_factorization_enclosed":true,"source_residual_method":native::residual::METHOD,"stream_source":canonical_eri::METHOD,"earlier_ao_rounding_enclosed":false,"finite_table_sf_enclosure":{"method":qemicore_common::schema::active_bound::SF_METHOD,"native_method":native::sf::METHOD,"separate_common_scalar":true,"replaces_coefficient_and_normal_ordering_terms":true,"full_circuit_certificate":false},"finite_table_angle_df_enclosure":{"method":qemicore_common::schema::active_bound::DF_METHOD,"native_method":native::df::METHOD,"requires_explicit_df_rotation_precision":true,"separate_common_scalar":true,"replaces_overlapping_representation_terms":true,"full_circuit_certificate":false},"finite_table_angle_thc_enclosure":{"method":qemicore_common::schema::active_bound::THC_METHOD,"native_method":native::thc::METHOD,"requires_explicit_thc_rotation_precision":true,"fixed_and_searched_rank":true,"factor_and_integral_objectives":true,"replaces_fit_coefficient_rotation_terms":true,"full_circuit_certificate":false},"uniform_enclosure":{"method":qemicore_common::schema::uniform_bound::METHOD,"native_method":native::uniform::METHOD,"requires_fixed_uniform_preparation":true,"df_requires_explicit_df_rotation_precision":true,"replaces_legacy_uniform_term":true,"full_circuit_certificate":false}})
}

pub(crate) fn workspace_bytes(ao: usize, n: usize, sector: Sector, space: Space) -> Result<u64> {
    let m = space.active.count_ones() as usize;
    Ok(
        native::work_plan(ao, n, ao * ao, m * m, sector, space)?.bytes
            + native::projection_workspace_bytes(ao, n, ao * ao, space)?,
    )
}

pub(crate) fn valid_convention(info: &ActiveBoundInfo) -> bool {
    if info.retained_input.is_some() {
        return super::retained::valid(info);
    }
    if let Some(input) = &info.factor_input {
        info.method == FACTOR_METHOD
            && info.model == FACTOR_MODEL
            && info.operator_construction.as_deref() == Some(native::CONSTRUCTION)
            && input.cholesky_threshold.is_finite()
            && input.cholesky_threshold > 0.
            && input
                .source_residual
                .as_ref()
                .is_some_and(|r| valid_residual(info, r))
    } else {
        info.method == super::METHOD
            && info.model == super::MODEL
            && info
                .operator_construction
                .as_deref()
                .is_none_or(|s| s == super::projection::METHOD)
    }
}

fn valid_residual(info: &ActiveBoundInfo, r: &SourceResidual) -> bool {
    if r.method != native::residual::METHOD
        || ![DENSE_SOURCE, canonical_eri::METHOD].contains(&r.source.as_str())
        || r.screening_threshold.to_bits()
            != qemicore_ints::Screening::default().threshold.to_bits()
        || [
            r.maximum_residual_upper_ha,
            r.weighted_residual_upper_ha,
            r.operator_norm_upper_ha,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v < 0.)
    {
        return false;
    }
    native::residual::compose_correction(r.operator_norm_upper_ha, info.minus_ha, info.plus_ha)
        .is_ok_and(|v| {
            v.map(f64::to_bits) == [r.combined_minus_ha.to_bits(), r.combined_plus_ha.to_bits()]
        })
}

/// Replace the prior diagonal model using actual AO source/factors/frame.
pub(crate) fn source_residual(
    ctx: &Ctx,
    basis: &qemicore_basis::BasisSet,
    eri: Option<&[f64]>,
    h: &Matrix<f64>,
    factors: &Cholesky,
    frame: &Frame,
    info: &mut ActiveBoundInfo,
) -> Result<qemicore_common::schema::error_term::ErrorTerm> {
    let screening = qemicore_ints::Screening::default();
    let evidence = with_source(ctx, h, factors, &frame.coefficients, |source| {
        if let Some(eri) = eri {
            native::residual::run(ctx, eri, source.factors, source.coefficients)
        } else {
            canonical_eri::run(ctx, basis, screening, |stream| {
                native::residual::run_with(ctx, source.factors, source.coefficients, |index| {
                    stream.get(index)
                })
            })
        }
    })?;
    let [minus, plus] = native::residual::compose_correction(
        evidence.operator_norm_upper_ha(),
        info.minus_ha,
        info.plus_ha,
    )?;
    let report = SourceResidual {
        method: native::residual::METHOD.into(),
        source: if eri.is_some() {
            DENSE_SOURCE
        } else {
            canonical_eri::METHOD
        }
        .into(),
        screening_threshold: screening.threshold,
        maximum_residual_upper_ha: evidence.maximum_residual_upper_ha(),
        weighted_residual_upper_ha: evidence.weighted_residual_upper_ha(),
        operator_norm_upper_ha: evidence.operator_norm_upper_ha(),
        combined_minus_ha: minus,
        combined_plus_ha: plus,
    };
    info.factor_input
        .as_mut()
        .ok_or_else(|| invalid("missing factor input binding"))?
        .source_residual = Some(report);
    let mut term = evidence.term();
    term.source = Some(format!(
        "Actual AO factorization residual in the actual selected full frame; active recompression is only in the active mismatch. {}",
        term.source.as_deref().unwrap_or(native::residual::METHOD)
    ));
    Ok(term)
}

pub(crate) fn report_plan(
    info: &ActiveBoundInfo,
    sector: Sector,
    space: Space,
) -> Result<WorkPlan> {
    if let Some(input) = &info.retained_input {
        return native::work_plan(
            info.ao_functions,
            info.full_orbitals,
            input.source_factors,
            input.actual_factors,
            sector,
            space,
        );
    }
    if let Some(input) = &info.factor_input {
        native::work_plan(
            info.ao_functions,
            info.full_orbitals,
            input.source_factors,
            input.actual_factors,
            sector,
            space,
        )
    } else {
        super::comparison::work_plan(info.ao_functions, info.full_orbitals, sector, space)
    }
}

fn with_source<T>(
    ctx: &Ctx,
    h: &Matrix<f64>,
    factors: &Cholesky,
    coefficients: &Matrix<f64>,
    run: impl FnOnce(native::Source<'_>) -> Result<T>,
) -> Result<T> {
    let n = factors.nbf;
    if n > 32
        || n != h.rows()
        || factors.rank > native::MAX_FACTORS
        || factors.rank.checked_mul(n * n) != Some(factors.vectors.len())
    {
        return Err(invalid("invalid bounded AO Cholesky factor shape"));
    }
    let _owned =
        ctx.reserve_memory((factors.vectors.len() as u64) * 8 + factors.rank as u64 * 64 + 4096)?;
    let mut matrices = Vec::with_capacity(factors.rank);
    for l in 0..factors.rank {
        ctx.child("active_factor_source")
            .progress(Some(l as u64), None, None);
        ctx.check_cancelled()?;
        let mut matrix = Matrix::square(n);
        for p in 0..n {
            for q in 0..n {
                matrix.set(p, q, factors.vectors[l * n * n + p * n + q]);
            }
        }
        matrices.push(matrix);
    }
    run(native::Source {
        one_body: h,
        factors: &matrices,
        coefficients,
    })
}

pub(crate) fn project(
    ctx: &Ctx,
    h: &Matrix<f64>,
    factors: &Cholesky,
    coefficients: &Matrix<f64>,
    space: &ActiveSpace,
) -> Result<qemicore_corr::active::factorized::Hamiltonian> {
    let selection = masks(space, coefficients.cols())?;
    let p = with_source(ctx, h, factors, coefficients, |source| {
        native::project(ctx, source, selection)
    })?;
    Ok(qemicore_corr::active::factorized::Hamiltonian {
        one_body: p.one_body,
        vectors: p.factors,
        core_energy: p.core_energy,
    })
}

pub(crate) fn compare(
    ctx: &Ctx,
    h: &Matrix<f64>,
    factors: &Cholesky,
    frame: &Frame,
    threshold: f64,
    active: native::Active<'_>,
) -> Result<ActiveBoundInfo> {
    let space = &frame.space;
    let selection = masks(space, frame.coefficients.cols())?;
    if !space.electrons.is_multiple_of(2) {
        return Err(invalid("enclosed factors require paired active electrons"));
    }
    let occupied = space.core.len() + space.electrons / 2;
    let sector = Sector {
        alpha: occupied,
        beta: occupied,
    };
    let plan = native::work_plan(
        h.rows(),
        frame.coefficients.cols(),
        factors.rank,
        active.factors.len(),
        sector,
        selection,
    )?;
    let _trial_storage = ctx.reserve_memory(8 * plan.selected_dimension as u64)?;
    let mut trial = vec![0.; plan.selected_dimension];
    trial[0] = 1.;
    let e = with_source(ctx, h, factors, &frame.coefficients, |source| {
        native::run(ctx, source, sector, selection, &trial, active)
    })?;
    Ok(ActiveBoundInfo {
        retained_input: None,
        factor_input: Some(FactorInput {
            source_residual: None,
            source_factors: e.source_factors(),
            actual_factors: e.active_factors(),
            cholesky_threshold: threshold,
        }),
        operator_construction: Some(native::CONSTRUCTION.into()),
        method: FACTOR_METHOD.into(),
        model: FACTOR_MODEL.into(),
        ao_functions: e.ao_functions(),
        full_orbitals: e.orbitals(),
        alpha_electrons: occupied,
        beta_electrons: occupied,
        core: space.core.clone(),
        active: space.active.clone(),
        full_dimension: e.dimensions().0,
        selected_dimension: e.dimensions().1,
        trial_upper_ha: e.trial_energy_upper_ha(),
        complement_lower_ha: e.complement_lower_ha(),
        coupling_upper_ha: e.coupling_norm_upper_ha(),
        restriction_loss_upper_ha: e.loss_upper_ha(),
        operator_mismatch_upper_ha: e.operator_mismatch_upper_ha(),
        active_scalar_ha: e.active_scalar_ha(),
        minus_ha: e.minus_ha(),
        plus_ha: e.plus_ha(),
    })
}
