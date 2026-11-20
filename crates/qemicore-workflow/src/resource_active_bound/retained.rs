//! Distinct retained-provider declarations; full native replay authenticates them.
use super::{ActiveBoundInfo, ActiveSpace, Matrix, Result, invalid};
use qemicore_common::{
    hash::content_hash,
    schema::{
        active_bound::{RETAINED_METHOD, RETAINED_MODEL, RetainedInput, SourceResidual},
        error_term::{ConfidenceBasis, ErrorTerm, TermKind},
        interaction::InteractionSpec,
        job::{EncodingSpec, JobSpec},
    },
};
use qemicore_ints::backend::native::mcmurchie_davidson::canonical_eri;
use qemicore_resource::budget::active_subspace::determinants::transformed::factorized as native;

pub(crate) const PROVIDERS: [&str; 3] = ["spectral", "thc", "selected-thc"];
pub(crate) const FRAME: &str = "native-retained-selected-frame/1";

pub(crate) fn supported(spec: &JobSpec) -> bool {
    let mut extra = spec.task.encoding.clone().unwrap_or_default();
    if extra.df_allocation.as_ref().is_some_and(|s| {
        extra.df_rotation_precision != Some(true)
            && !crate::resource_df_allocation::rotations_requested(s)
    }) || (extra.sf_allocation.is_some()
        && extra.thc_allocation.is_some()
        && extra.joint_allocation != Some(true))
        || extra
            .thc_allocation
            .is_some_and(|s| s.rank_window.is_some())
    {
        return false;
    }
    extra.sf_allocation = None;
    extra.df_allocation = None;
    extra.thc_allocation = None;
    extra.joint_allocation = None;
    extra.coefficient_bits = None;
    extra.rotation_bits = None;
    extra.df_rotation_precision = None;
    extra.uniform_preparation = None;
    extra.thc_rotation_precision = None;
    extra.thc_preparation_bits = None;
    // Counted from the final enclosed rows; it changes none of them.
    extra.logical_counts = None;
    super::construction_requested(spec)
        && matches!(
            spec.engine.interaction,
            Some(
                InteractionSpec::Spectral { .. }
                    | InteractionSpec::Thc { .. }
                    | InteractionSpec::Automatic { .. }
            )
        )
        && spec.engine.cholesky_threshold.is_none()
        && spec.task.spectral.is_none()
        && spec.task.sparsity.is_none()
        && (!crate::resource_thc::rotation::requested(spec)
            || spec
                .engine
                .interaction
                .as_ref()
                .and_then(crate::resource_thc::precision::retained_rank)
                .is_some())
        && extra == EncodingSpec::default()
}

pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({"method":RETAINED_METHOD,"native_method":native::retained::METHOD,
        "providers":PROVIDERS,"requires":"closed-shell pinned or automatic resource job; diagnostic=enclosed; construction=enclosed-hermitian",
        "original_ao_screening":0.0,"all_selectors":true,"classical_operator_unchanged":true,
        "spectral_active_factors":"native enclosed-Hermitian projection; no legacy-array repair",
        "thc_active_factors":"actual symmetric transported-leaf reconstruction",
        "full_native_replay":true,"finite_encoding_certificates":true,"allocation":true,
        "allocation_families":["sf-prefix-coefficient-uniform","df-threshold-coefficient-orbital-uniform","transported-thc-widths"],
        "joint_preparation_aware_allocation":true,"thc_allocation_refit":false,
        "sf_enclosure":true,"df_enclosure_requires_explicit_angles":true,
        "thc_enclosure_requires_explicit_angles":true,"thc_refit":false,
        "fixed_uniform_and_thc_preparation":true,"df_threshold":0.0,
        "automatic_providers":true,"automatic_fixed_encoding_and_preparation":true,
        "automatic_enclosed_allocation":true,"automatic_allocation_eligible_rows_only":true,
        "automatic_joint_decisions_per_candidate":true,"external_runtime":false})
}

pub(crate) fn report(
    e: &native::retained::Evidence,
    space: &ActiveSpace,
    coefficients: &Matrix<f64>,
    provider: &str,
) -> Result<ActiveBoundInfo> {
    let a = e.active();
    let r = e.source();
    let [minus, plus] = e.correction_ha();
    let info = ActiveBoundInfo {
        retained_input: Some(RetainedInput {
            native_method: native::retained::METHOD.into(),
            provider: provider.into(),
            full_frame_hash: content_hash(
                &(
                    coefficients.rows(),
                    coefficients.cols(),
                    coefficients.as_slice(),
                ),
                FRAME,
            )?
            .to_string(),
            source_factors: r.factors(),
            actual_factors: a.active_factors(),
            source_residual: SourceResidual {
                method: native::residual::METHOD.into(),
                source: canonical_eri::METHOD.into(),
                screening_threshold: 0.,
                maximum_residual_upper_ha: r.maximum_residual_upper_ha(),
                weighted_residual_upper_ha: r.weighted_residual_upper_ha(),
                operator_norm_upper_ha: r.operator_norm_upper_ha(),
                combined_minus_ha: minus,
                combined_plus_ha: plus,
            },
        }),
        factor_input: None,
        operator_construction: Some(native::CONSTRUCTION.into()),
        method: RETAINED_METHOD.into(),
        model: RETAINED_MODEL.into(),
        ao_functions: a.ao_functions(),
        full_orbitals: a.orbitals(),
        alpha_electrons: a.sector().alpha,
        beta_electrons: a.sector().beta,
        core: space.core.clone(),
        active: space.active.clone(),
        full_dimension: a.dimensions().0,
        selected_dimension: a.dimensions().1,
        trial_upper_ha: a.trial_energy_upper_ha(),
        complement_lower_ha: a.complement_lower_ha(),
        coupling_upper_ha: a.coupling_norm_upper_ha(),
        restriction_loss_upper_ha: a.loss_upper_ha(),
        operator_mismatch_upper_ha: a.operator_mismatch_upper_ha(),
        active_scalar_ha: a.active_scalar_ha(),
        minus_ha: a.minus_ha(),
        plus_ha: a.plus_ha(),
    };
    super::term(&info)?;
    Ok(info)
}

pub(crate) fn valid(info: &ActiveBoundInfo) -> bool {
    let Some(input) = &info.retained_input else {
        return false;
    };
    let r = &input.source_residual;
    info.factor_input.is_none()
        && info.method == RETAINED_METHOD
        && info.model == RETAINED_MODEL
        && info.operator_construction.as_deref() == Some(native::CONSTRUCTION)
        && input.native_method == native::retained::METHOD
        && PROVIDERS.contains(&input.provider.as_str())
        && input.full_frame_hash.len() == 64
        && input.full_frame_hash.bytes().all(|b| b.is_ascii_hexdigit())
        && input.source_factors <= native::MAX_FACTORS
        && input.actual_factors <= native::MAX_FACTORS
        && r.method == native::residual::METHOD
        && r.source == canonical_eri::METHOD
        && r.screening_threshold.to_bits() == 0_f64.to_bits()
        && [
            r.maximum_residual_upper_ha,
            r.weighted_residual_upper_ha,
            r.operator_norm_upper_ha,
        ]
        .iter()
        .all(|v| v.is_finite() && *v >= 0.)
        && native::residual::compose_correction(
            r.operator_norm_upper_ha,
            info.minus_ha,
            info.plus_ha,
        )
        .is_ok_and(|v| {
            v.map(f64::to_bits) == [r.combined_minus_ha.to_bits(), r.combined_plus_ha.to_bits()]
        })
}

pub(crate) fn source_term(info: &ActiveBoundInfo) -> Result<ErrorTerm> {
    if !valid(info) {
        return Err(invalid("invalid retained AO-source declaration"));
    }
    let input = info
        .retained_input
        .as_ref()
        .expect("validated retained source");
    let mut term = ErrorTerm::symmetric(
        TermKind::Factorization,
        input.source_residual.operator_norm_upper_ha,
        ConfidenceBasis::Bound,
    );
    term.source = Some(format!(
        "{RETAINED_METHOD}: actual unscreened original AO tensor minus reconstructed {} provider factors in the complete selected frame. Includes upstream factorization, provider reconstruction and replacement once, without a threshold/PSD premise. Active mismatch and later encodings are separate; physical source/SCF accuracy is not certified.",
        input.provider
    ));
    Ok(term)
}
